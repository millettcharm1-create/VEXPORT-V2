//! Vexport's D3D12 runtime (the repository's `d3d12/`, built as `vexport.exe`).
//!
//! Its settings are `VEXPORT_*`. Scripts written for the VIctory runtime this code grew from (GPL-3.0, Marvisak and the
//! forks credited in README.md) name them `VICTORY_*`, and those written for Leonida (the fork this one was renamed
//! from, 2026-11-29) `LEONIDA_*`: such a name still works, standing for `VEXPORT_*` where that is not set itself
//! (a `LEONIDA_` one before a `VICTORY_` one).

/// The `VEXPORT_` settings to set for the environment `vars`: one per `VICTORY_X` or `LEONIDA_X` whose
/// `VEXPORT_X` is not set.
pub fn settings_names<I>(vars: I) -> Vec<(String, String)>
where
    I: IntoIterator<Item = (String, String)>,
{
    let vars: Vec<(String, String)> = vars.into_iter().collect();
    let set: std::collections::HashSet<&str> = vars.iter().map(|(k, _)| k.as_str()).collect();
    let mut out: Vec<(String, String)> = vars
        .iter()
        .filter_map(|(k, v)| {
            let (rank, rest) = OLD_PREFIXES.iter().enumerate().find_map(|(i, p)| Some((i, k.strip_prefix(p)?)))?;
            if rest.is_empty() {
                return None;
            }
            let name = format!("VEXPORT_{rest}");
            (!set.contains(name.as_str())).then(|| (rank, name, v.clone()))
        })
        .fold(Vec::<(usize, String, String)>::new(), |mut all, (rank, name, value)| {
            // One per name: the older prefix of the two gives way to the newer.
            match all.iter_mut().find(|(_, n, _)| *n == name) {
                Some(have) if rank < have.0 => *have = (rank, name, value),
                Some(_) => {}
                None => all.push((rank, name, value)),
            }
            all
        })
        .into_iter()
        .map(|(_, name, value)| (name, value))
        .collect();
    out.sort();
    out
}

/// The prefixes older scripts use, the newer first (assembled so a rebrand script does not rewrite them).
const OLD_PREFIXES: [&str; 2] = [concat!("LEO", "NIDA_"), concat!("VIC", "TORY_")];
/// The oldest of them, for the tests.
#[cfg(test)]
const OLD_PREFIX: &str = OLD_PREFIXES[1];

/// Applies [`settings_names`] to this process. Called first thing in `main`, before any thread starts.
pub fn apply_settings_names() {
    for (k, v) in settings_names(std::env::vars()) {
        // SAFETY: called at the start of `main`, before the runtime starts any thread, so nothing reads the
        // environment concurrently.
        unsafe { std::env::set_var(k, v) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    fn old(rest: &str) -> String {
        format!("{OLD_PREFIX}{rest}")
    }

    #[test]
    fn older_names_stand_for_vexport_ones() {
        let got = settings_names(vec![(old("RENDER_SCALE"), "0.5".into()), ("PATH".into(), "x".into())]);
        assert_eq!(got, vars(&[("VEXPORT_RENDER_SCALE", "0.5")]));
    }

    #[test]
    fn vexport_name_wins() {
        let got = settings_names(vec![(old("RELAY"), "1".into()), ("VEXPORT_RELAY".into(), "2".into())]);
        assert!(got.is_empty());
    }

    /// A name of the fork this was renamed from stands for this one's too, and wins over the oldest.
    #[test]
    fn leonida_names_stand_for_vexport_ones() {
        let leo = |rest: &str| format!("{}{rest}", OLD_PREFIXES[0]);
        let got = settings_names(vec![(leo("RELAY"), "2".into()), (old("RELAY"), "1".into()), (leo("LOG"), "info".into())]);
        assert_eq!(got, vars(&[("VEXPORT_LOG", "info"), ("VEXPORT_RELAY", "2")]));
    }

    #[test]
    fn bare_prefix_is_ignored() {
        assert!(settings_names(vec![(old(""), "1".into())]).is_empty());
    }
}
