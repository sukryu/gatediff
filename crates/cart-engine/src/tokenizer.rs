use std::collections::HashMap;

use anyhow::{anyhow, Context, Result};
use regex::Regex;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfBpeModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<serde_json::Value>,
}

/// Pure-Rust Byte-Level BPE tokenizer compatible with HuggingFace `tokenizer.json`
/// (Llama-3 / BitNet b1.58 2B4T). Zero C/C++ dependencies.
pub struct BpeTokenizer {
    encoder: HashMap<String, u32>,
    decoder: Vec<String>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre_re: Regex,
    pub bos_id: u32,
    pub eos_id: u32,
    pub eot_id: u32,
}

impl BpeTokenizer {
    pub fn from_json_bytes(raw: &[u8]) -> Result<Self> {
        let parsed: HfTokenizerJson =
            serde_json::from_slice(raw).context("failed to parse tokenizer.json")?;

        let mut encoder = parsed.model.vocab;
        let mut special_tokens = Vec::new();
        for tok in parsed.added_tokens {
            encoder.insert(tok.content.clone(), tok.id);
            if tok.special || tok.content.starts_with("<|") {
                special_tokens.push((tok.content, tok.id));
            }
        }
        // Longest special token first for greedy matching.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let max_id = encoder.values().copied().max().unwrap_or(0) as usize;
        let mut decoder = vec![String::new(); max_id + 1];
        for (tok, &id) in &encoder {
            decoder[id as usize] = tok.clone();
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                serde_json::Value::String(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_unicode();
        // Llama-3 / GPT-4 style pre-tokenizer without unsupported lookahead.
        let pre_re = Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+",
        )
        .map_err(|e| anyhow!("invalid BPE regex: {e}"))?;

        let bos_id = encoder
            .get("<|begin_of_text|>")
            .or_else(|| encoder.get("<|endoftext|>"))
            .copied()
            .unwrap_or(128_000);
        let eos_id = encoder
            .get("<|end_of_text|>")
            .or_else(|| encoder.get("<|im_end|>"))
            .or_else(|| encoder.get("<|endoftext|>"))
            .copied()
            .unwrap_or(128_001);
        let eot_id = encoder
            .get("<|eot_id|>")
            .or_else(|| encoder.get("<|im_end|>"))
            .or_else(|| encoder.get("<|endoftext|>"))
            .copied()
            .unwrap_or(128_009);

        Ok(Self {
            encoder,
            decoder,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            pre_re,
            bos_id,
            eos_id,
            eot_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token occurrence.
            let mut best: Option<(usize, usize, u32)> = None;
            for (stok, sid) in &self.special_tokens {
                if let Some(pos) = rest.find(stok.as_str()) {
                    let take = match best {
                        None => true,
                        Some((bp, blen, _)) => pos < bp || (pos == bp && stok.len() > blen),
                    };
                    if take {
                        best = Some((pos, stok.len(), *sid));
                    }
                }
            }
            match best {
                Some((pos, slen, sid)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out);
                    }
                    out.push(sid);
                    rest = &rest[pos + slen..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let mut matches: Vec<&str> = self.pre_re.find_iter(text).map(|m| m.as_str()).collect();
        // Emulate `\s+(?!\S)` from Llama-3 regex: if a whitespace-only token of len >= 2 is
        // followed by a non-whitespace token (and doesn't contain newlines), split off the last space.
        let mut i = 0;
        while i < matches.len() {
            let cur = matches[i];
            if cur.len() > 1
                && cur.bytes().all(|b| b == b' ' || b == b'\t')
                && i + 1 < matches.len()
                && !matches[i + 1].starts_with(char::is_whitespace)
            {
                let split_at = cur.len() - 1;
                let a = &cur[..split_at];
                let b = &cur[split_at..];
                matches[i] = a;
                matches.insert(i + 1, b);
                i += 2;
            } else {
                i += 1;
            }
        }

        for piece in matches {
            let mut word: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();
            if word.len() > 1 {
                loop {
                    let mut best_rank = usize::MAX;
                    let mut best_idx = None;
                    for j in 0..word.len() - 1 {
                        if let Some(&r) = self.merges.get(&(word[j].clone(), word[j + 1].clone())) {
                            if r < best_rank {
                                best_rank = r;
                                best_idx = Some(j);
                            }
                        }
                    }
                    let Some(idx) = best_idx else {
                        break;
                    };
                    let merged = format!("{}{}", word[idx], word[idx + 1]);
                    word[idx] = merged;
                    word.remove(idx + 1);
                    if word.len() == 1 {
                        break;
                    }
                }
            }
            for tok in word {
                if let Some(&id) = self.encoder.get(&tok) {
                    out.push(id);
                }
            }
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(piece) = self.decoder.get(id as usize) else {
            return String::new();
        };
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return piece.clone();
        }
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special && self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                continue;
            }
            let Some(piece) = self.decoder.get(id as usize) else {
                continue;
            };
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                bytes.extend_from_slice(piece.as_bytes());
                continue;
            }
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn build_gpt2_byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u16> = Vec::with_capacity(256);
    bs.extend(33u16..=126);
    bs.extend(161u16..=172);
    bs.extend(174u16..=255);
    let mut cs = bs.clone();
    let mut n = 0u16;
    for b in 0u16..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(u32::from(c)).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn golden_bitnet_2b4t_tokenizer_parity() {
        let p = Path::new(
            "/home/jinhyeok/.cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T/snapshots/04c3b9ad9361b824064a1f25ea60a8be9599b127/tokenizer.json",
        );
        if !p.exists() {
            return;
        }
        let raw = std::fs::read(p).unwrap();
        let tok = BpeTokenizer::from_json_bytes(&raw).unwrap();
        let prompt = "<|begin_of_text|>System: You are a helpful AI.<|eot_id|>User: What is the capital of France? Answer in one word.<|eot_id|>Assistant: ";
        let ids = tok.encode(prompt);
        let expected: Vec<u32> = vec![
            128000, 2374, 25, 1472, 527, 264, 11190, 15592, 13, 128009, 1502, 25, 3639, 374, 279,
            6864, 315, 9822, 30, 22559, 304, 832, 3492, 13, 128009, 72803, 25, 220,
        ];
        assert_eq!(ids, expected);
        assert_eq!(tok.decode_token(60704), "Paris");
    }
}
