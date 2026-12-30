//! File-backed size and throughput gates. A benchmark can measure a subset,
//! but every supplied measurement has to pass before any limit can change.
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::Value;
use spliff_apps::Result;
use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    fmt, fs,
    io::Write,
    path::Path,
    process::Command,
};
use toml_edit::DocumentMut;

pub const USAGE: &str = "spliff ratchet check <results.json>\n\
                         spliff ratchet update --tighten-only <results.json>";
const FILE: &str = "benchmarks/ratchet.toml";
const BUILT_IN: &str = include_str!("../../../benchmarks/ratchet.toml");

fn validate(name: &str, value: f64) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("{name} must be finite and positive").into());
    }
    if name.ends_with("_bytes") && (value.fract() != 0.0 || value > u32::MAX as f64) {
        return Err(format!("{name} must be a whole number of bytes in u32 range").into());
    }
    Ok(value)
}

fn limit(doc: &DocumentMut, name: &str) -> Result<f64> {
    let item = doc
        .get(name)
        .ok_or_else(|| format!("missing bound {name}"))?;
    let value = item
        .as_float()
        .or_else(|| item.as_integer().map(|x| x as f64))
        .ok_or_else(|| format!("invalid bound {name}"))?;
    validate(name, value)
}

// Only remove a whole direction token. Hardware names such as m2max
// must survive the conversion from a bound to a measurement key.
fn direction(name: &str) -> Result<(bool, usize)> {
    if name.ends_with('_') {
        return Err(format!("invalid bound name: {name}").into());
    }
    let mut found = None;
    let mut offset = 0;
    for token in name.split_inclusive('_') {
        if matches!(token, "_" | "max" | "min") {
            return Err(format!("invalid bound name: {name}").into());
        }
        if matches!(token, "max_" | "min_") {
            if found.is_some() || offset + token.len() == name.len() {
                return Err(format!("ambiguous bound direction: {name}").into());
            }
            found = Some((token == "min_", offset));
        }
        offset += token.len();
    }
    found.ok_or_else(|| format!("bound has no direction: {name}").into())
}

fn check(name: &str, measured: f64, bound: f64) -> Result<()> {
    let (floor, _) = direction(name)?;
    if (floor && measured < bound) || (!floor && measured > bound) {
        let op = if floor { "<" } else { ">" };
        return Err(format!("{name} regression: {measured} {op} {bound}").into());
    }
    Ok(())
}

fn check_previous(current: &DocumentMut, previous: &str) -> Result<()> {
    let previous = previous.parse::<DocumentMut>()?;
    for (name, _) in previous.iter() {
        check(name, limit(current, name)?, limit(&previous, name)?)?;
    }
    Ok(())
}

// Also catch manual edits to the TOML, including a loosening committed before
// rebuilding the binary. Only revisions touching this file need to be read.
fn history(root: &Path, current: &DocumentMut) -> Result<()> {
    check_previous(current, BUILT_IN)?;
    if !root.join(".git").try_exists()? {
        return Ok(()); // exported source tree
    }
    let git = |args: &[&str]| -> Result<String> {
        let output = Command::new("git").current_dir(root).args(args).output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
        }
        Ok(String::from_utf8(output.stdout)?)
    };
    if git(&["rev-parse", "--is-shallow-repository"])?.trim() == "true" {
        return Err("shallow clone cannot verify ratchet history".into());
    }
    let log = git(&[
        "log",
        "--full-history",
        "-m",
        "--format=%H",
        "--no-renames",
        "--diff-filter=AM",
        "HEAD",
        "--",
        FILE,
    ])?;
    let revs: BTreeSet<_> = log.lines().collect();
    if revs.is_empty() {
        return Err(format!("no git history found for {FILE}").into());
    }
    for rev in revs {
        let previous = git(&["show", &format!("{rev}:{FILE}")])?;
        check_previous(current, &previous).map_err(|err| format!("{FILE} vs {rev}: {err}"))?;
    }
    Ok(())
}

// Deserializing straight to a JSON object would let a duplicate key hide a
// regression. Reject duplicates before resolving the benchmark aliases.
struct Fields;
impl<'de> Visitor<'de> for Fields {
    type Value = BTreeMap<String, Value>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a flat JSON object of measurements")
    }

    fn visit_map<M: MapAccess<'de>>(
        self,
        mut map: M,
    ) -> std::result::Result<Self::Value, M::Error> {
        let mut fields = BTreeMap::new();
        while let Some(name) = map.next_key::<String>()? {
            match fields.entry(name) {
                Entry::Vacant(field) => {
                    field.insert(map.next_value::<Value>()?);
                }
                Entry::Occupied(field) => {
                    return Err(de::Error::custom(format!("duplicate field {}", field.key())));
                }
            }
        }
        Ok(fields)
    }
}

fn measurements(doc: &DocumentMut, json: &str) -> Result<BTreeMap<String, f64>> {
    let mut parser = serde_json::Deserializer::from_str(json);
    let mut fields = parser.deserialize_map(Fields)?;
    parser.end()?;
    if fields.remove("clean").and_then(|v| v.as_bool()) != Some(true) {
        return Err("benchmark was not clean".into());
    }
    for (key, expected) in [
        ("wasm_imports", 0),
        ("false_accepts", 0),
        ("trials", 200),
        ("tamper_rejections", 25),
    ] {
        if fields.remove(key).and_then(|v| v.as_u64()) != Some(expected) {
            return Err(format!("expected {key} = {expected}").into());
        }
    }
    let mut aliases = BTreeMap::from([
        ("proof_bytes".to_owned(), "single_table_max_bytes"),
        ("wasm_bytes".to_owned(), "wasm_binary_max_bytes"),
        ("median_ms".to_owned(), "wasm_simd128_single_table_max_ms"),
    ]);
    for (name, _) in doc.iter() {
        limit(doc, name)?;
        let (_, offset) = direction(name)?;
        let mut short = name.to_owned();
        short.replace_range(offset..offset + 4, "");
        for alias in [name.to_owned(), short] {
            if matches!(alias.as_str(), "clean" | "wasm_imports" | "false_accepts" | "trials"
                | "tamper_rejections" | "prepare_ms" | "p95_ms")
                || aliases.insert(alias, name).is_some_and(|previous| previous != name)
            {
                return Err(format!("ambiguous metric alias for {name}").into());
            }
        }
    }

    let mut values = BTreeMap::new();
    for (key, value) in fields {
        let number = || value.as_f64().ok_or_else(|| format!("expected a number for {key}"));
        if matches!(key.as_str(), "prepare_ms" | "p95_ms") {
            validate(&key, number()?)?;
            continue;
        }
        let name = *aliases
            .get(&key)
            .ok_or_else(|| format!("unknown metric {key}"))?;
        // Parse byte counts as integers before any floating-point rounding.
        let measured = if name.ends_with("_bytes") {
            let bytes = value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("expected a u32 byte count for {key}"))?;
            f64::from(bytes)
        } else {
            number()?
        };
        if values.insert(name.to_owned(), validate(name, measured)?).is_some() {
            return Err(format!("duplicate metric {name}").into());
        }
    }
    if values.is_empty() {
        return Err("no benchmark measurements".into());
    }
    Ok(values)
}

fn replace(path: &Path, original: &str, updated: &str) -> Result<()> {
    // Exclusive creation serializes writers. Check for a stale read after
    // acquiring the slot, then atomically replace the original on success.
    let tmp = path.with_extension("toml.tmp");
    let mut out = fs::File::create_new(&tmp)?;
    let result = (|| -> Result<()> {
        out.write_all(updated.as_bytes())?;
        out.sync_all()?;
        if fs::read_to_string(path)? != original {
            return Err("ratchet changed during update, retry".into());
        }
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        if let Err(e) = fs::remove_file(&tmp) {
            eprintln!("cannot remove {}: {e}", tmp.display());
        }
    }
    result
}

fn apply(root: &Path, json: &str, update: bool) -> Result<()> {
    let path = root.join(FILE);
    let original = fs::read_to_string(&path)?;
    let mut doc = original.parse::<DocumentMut>()?;
    let values = measurements(&doc, json)?;
    history(root, &doc)?;
    let mut changed = 0;
    for (name, &value) in &values {
        let bound = limit(&doc, name)?;
        check(name, value, bound)?;
        if update && value != bound {
            let item = doc[name].as_value_mut().ok_or("invalid ratchet bound")?;
            let decor = item.decor().clone();
            *item = if name.ends_with("_bytes") {
                (value as i64).into()
            } else {
                value.into()
            };
            *item.decor_mut() = decor;
            changed += 1;
        }
    }
    if changed > 0 {
        replace(&path, &original, &doc.to_string())?;
    }
    println!(
        "PASS  {} measurements, {changed} bounds tightened",
        values.len()
    );
    Ok(())
}

pub fn run(args: impl Iterator<Item = std::ffi::OsString>) -> Result<()> {
    let args: Vec<_> = args.collect();
    let (update, file) = match args.as_slice() {
        [op, file] if op == "check" => (false, file),
        [op, flag, file] if op == "update" && flag == "--tighten-only" => (true, file),
        [op] if op == "--help" || op == "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        _ => return Err(USAGE.into()),
    };
    let cwd = std::env::current_dir()?;
    let root = cwd
        .ancestors()
        .find(|p| p.join(FILE).is_file())
        .ok_or_else(|| format!("cannot find {FILE} in this checkout"))?;
    apply(root, &fs::read_to_string(file)?, update)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_preserve_device_names_and_reject_collisions() {
        let doc = BUILT_IN.parse::<DocumentMut>().unwrap();
        let json = r#"{"clean":true,"wasm_imports":0,"false_accepts":0,"trials":200,
            "tamper_rejections":25,"m2max_metal_amx_sha256_64k_ms":38}"#;
        assert_eq!(measurements(&doc, json).unwrap()["m2max_metal_amx_sha256_64k_max_ms"], 38.0);
        let duplicate = json.replace(":38}", r#":38,"m2max_metal_amx_sha256_64k_max_ms":39}"#);
        assert!(measurements(&doc, &duplicate).is_err());
        let mut doc = doc;
        doc["m2max_metal_amx_sha256_64k_min_ms"] = toml_edit::value(1);
        assert!(measurements(&doc, json).is_err());
        assert!(check("min_speed", 1.0, 2.0).is_err());
        assert!(direction("a_min_max_ms").is_err());
        assert!(direction("max__ms").is_err());
        assert!(direction("max_ms_").is_err());
    }

    #[test]
    fn byte_counts_and_clean_metadata_are_exact() {
        let doc = BUILT_IN.parse::<DocumentMut>().unwrap();
        let json = r#"{"clean":true,"wasm_imports":0,"false_accepts":0,"trials":200,
            "tamper_rejections":25,"proof_bytes":42}"#;
        assert_eq!(measurements(&doc, json).unwrap()["single_table_max_bytes"], 42.0);
        for value in ["0", "-1", "42.00000000000000001", "4294967296", "null"] {
            assert!(measurements(&doc, &json.replace(":42", &format!(":{value}"))).is_err());
        }
        assert!(measurements(&doc, &json.replace("true", r#"false,"clean":true"#)).is_err());
        assert!(measurements(&doc, &format!("{json} {{}}")).is_err());
        assert!(check_previous(&doc, "single_table_max_bytes = 1").is_err());
        assert!(check_previous(&doc, "removed_min_speed = 1").is_err());
    }
}
