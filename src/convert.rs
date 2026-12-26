//! Turns a BERT model as it is published (safetensors, 32 bits per number) into one small GGUF file.

use crate::{Result, gguf::Writer, json::Json};

pub fn bert(safetensors: &[u8], config: &str, vocabulary: &str) -> Result<Vec<u8>> {
    let config = Json::parse(config)?;
    let mut out = Writer::default();
    out.text("general.architecture", "bert");
    for (ours, theirs) in [("layers", "num_hidden_layers"), ("heads", "num_attention_heads"), ("eps", "layer_norm_eps")] {
        let value = config.get(theirs).and_then(Json::number).ok_or(format!("config.json has no {theirs}"))?;
        out.number(&format!("bert.{ours}"), value);
    }
    out.texts("tokens", &vocabulary.lines().map(String::from).collect::<Vec<_>>());

    let header_len = safetensors.first_chunk().map(|b| u64::from_le_bytes(*b) as usize).ok_or("empty file")?;
    let header = safetensors[8..].get(..header_len).ok_or("the file is cut off")?;
    let header = Json::parse(std::str::from_utf8(header).map_err(|e| e.to_string())?)?;
    let data = &safetensors[8 + header_len..];
    let Json::Object(entries) = header else { return Err("not a safetensors file".into()) };
    for (name, entry) in &entries {
        if entry.get("dtype").and_then(Json::text) != Some("F32") {
            continue;
        }
        let numbers = |key: &str| -> Option<Vec<usize>> {
            entry.get(key)?.list()?.iter().map(|n| n.number().map(|n| n as usize)).collect()
        };
        let (shape, range) = numbers("shape").zip(numbers("data_offsets")).ok_or("not a safetensors file")?;
        let bytes = data.get(range[0]..range[1]).ok_or("the file is cut off")?;
        let values: Vec<f32> = bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        // The re-ranking model has the same parts, with "bert." in front of the names.
        let name = name.strip_prefix("bert.").unwrap_or(name);
        match shape[..] {
            [_, cols] => out.matrix(name, cols, &values),
            _ => out.floats(name, &values),
        }
    }
    Ok(out.finish())
}
