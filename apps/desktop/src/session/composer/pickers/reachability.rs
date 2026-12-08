//! Fork feature, not in the official app: a green or red dot on each model row of the model
//! picker, saying whether its provider answers. A provider with a `baseURL` in the opencode
//! config (a local engine: llama.cpp, Nib, hipfire) is up when `GET <baseURL>/models` answers;
//! every other provider is up while the internet answers. Checked each time the picker opens.
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use opencode_kernel::Slot;

use crate::App;

/// Stands for every provider without a `baseURL`: they are up while the internet is.
const CLOUD: &str = "";
// ponytail: one host stands for every cloud provider; probe each provider's own API if that ever misleads.
const CLOUD_URL: &str = "https://api.anthropic.com";
const TIMEOUT: Duration = Duration::from_millis(1500);
/// Tailscale outbound proxy: with tailscaled on userspace-networking there is
/// no TUN interface, so direct tailnet connections expire.
const PROXY: &str = "http://localhost:1055";
/// Between rounds, so the composer's dot follows an engine started or stopped meanwhile.
const EVERY: Duration = Duration::from_secs(20);

#[derive(Default)]
pub(crate) struct Reach {
    /// Providers with their own `baseURL`, as of the last opening.
    local: HashSet<String>,
    /// The last answer per provider (`CLOUD` for the rest); kept while a new round runs.
    known: HashMap<String, bool>,
    phase: Phase,
}

#[derive(Default)]
enum Phase {
    /// Never checked yet.
    #[default]
    Fresh,
    /// Waiting for the next round, due at `next`.
    Idle { next: Instant },
    Probing { rx: Receiver<(String, bool)> },
}

pub(crate) static REACH: Slot<Reach> = Slot::new();

enum Event {
    Opened { local: HashSet<String>, rx: Receiver<(String, bool)> },
    Answer(String, bool),
    Done,
}

/// Opening while a round runs starts a new one; its old receiver is dropped with its answers.
fn step(r: &mut Reach, event: Event) {
    match event {
        Event::Opened { local, rx } => {
            r.local = local;
            r.phase = Phase::Probing { rx };
        }
        Event::Answer(provider, up) => {
            r.known.insert(provider, up);
        }
        Event::Done => r.phase = Phase::Idle { next: Instant::now() + EVERY },
    }
}

/// A 2xx answer means the engine is there; 4xx/5xx (e.g. the proxy's 502 for
/// a stopped engine) and any connection failure count as down.
fn answers(url: &str, use_proxy: bool) -> bool {
    let agent: ureq::Agent = agent_config(use_proxy).build().into();
    agent.get(url).call().map(|r| (200..300).contains(&r.status().as_u16())).unwrap_or(false)
}

/// Local engines are behind tailscaled userspace-networking (no TUN, direct
/// connections expire): their probes route through the outbound proxy. The
/// internet-facing cloud probe stays direct.
fn agent_config(use_proxy: bool) -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    // Start with no proxy: the cloud probe answers from the internet, never from the tailnet
    // outbound proxy (the environment may set one). Local engines get it explicitly below.
    let builder = net_trust::agent_config().proxy(None).timeout_global(Some(TIMEOUT)).http_status_as_error(false);
    if use_proxy {
        builder.proxy(Some(ureq::Proxy::new(PROXY).expect("PROXY is a valid URL")))
    } else {
        builder
    }
}

/// Starts a round of checks; called when the model picker opens.
pub(crate) fn open(s: &mut App) {
    let local = crate::plugin_host::services::app_meta::provider_base_urls();
    let names: HashSet<String> = local.keys().cloned().collect();
    let (tx, rx) = mpsc::channel();
    let waker = (*s.waker).clone();
    let mut jobs: Vec<(String, String)> = local.into_iter().map(|(p, base)| (p, format!("{}/models", base.trim_end_matches('/')))).collect();
    jobs.push((CLOUD.to_owned(), CLOUD_URL.to_owned()));
    for (provider, url) in jobs {
        let (tx, waker) = (tx.clone(), waker.clone());
        let use_proxy = provider != CLOUD;
        std::thread::spawn(move || {
            tx.send((provider, answers(&url, use_proxy))).ok();
            if let Some(waker) = waker {
                waker();
            }
        });
    }
    step(s.kernel.slots.get_mut(&REACH), Event::Opened { local: names, rx });
}

/// Takes the answers that have arrived, and starts the next round when it is due.
pub(crate) fn poll(s: &mut App) -> bool {
    let mut events = Vec::new();
    {
        let rx = match &s.kernel.slots.untracked(&REACH).phase {
            Phase::Probing { rx } => rx,
            Phase::Idle { next } if Instant::now() >= *next && s.live() => {
                open(s);
                return false;
            }
            Phase::Fresh if s.live() => {
                open(s);
                return false;
            }
            _ => return false,
        };
        loop {
            match rx.try_recv() {
                Ok((p, up)) => events.push(Event::Answer(p, up)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    events.push(Event::Done);
                    break;
                }
            }
        }
    }
    if events.is_empty() {
        return false;
    }
    let done = matches!(events.last(), Some(Event::Done));
    let r = s.kernel.slots.get_mut(&REACH);
    for e in events {
        step(r, e);
    }
    if done && let Some(waker) = (*s.waker).clone() {
        // Frames stop while the app is idle: wake it when the next round is due.
        std::thread::spawn(move || {
            std::thread::sleep(EVERY);
            waker();
        });
    }
    true
}

/// What the dot says for `provider`: nothing until its first answer.
pub(crate) fn up(s: &App, provider: &str) -> Option<bool> {
    let r = s.kernel.slots.untracked(&REACH);
    let key = if r.local.contains(provider) { provider } else { CLOUD };
    r.known.get(key).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_engine_probe_routes_through_localhost_1055() {
        let agent = agent_config(true).build();
        let proxy = agent.proxy().expect("local probe must carry the proxy");
        assert_eq!(proxy.host(), "localhost");
        assert_eq!(proxy.port(), 1055);
    }

    #[test]
    fn cloud_probe_stays_direct() {
        let agent = agent_config(false).build();
        assert!(agent.proxy().is_none(), "internet probe must not carry the proxy");
    }
}
