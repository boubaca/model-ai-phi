use crate::utils::{common_prefix_len, select_device, MODEL_BUNDLE};
use anyhow::Error as E;
use axum::extract::ws::{Message, WebSocket};
use candle_core::{IndexOp, Tensor};
use candle_transformers::generation::LogitsProcessor;
use futures_util::stream::SplitSink;
use futures_util::SinkExt;
use std::sync::Arc;

static DEVICE: once_cell::sync::OnceCell<Arc<candle_core::Device>> = once_cell::sync::OnceCell::new();
pub fn device() -> Arc<candle_core::Device> {
    DEVICE
        .get_or_init(|| {
            let device = select_device();
            Arc::new(device.unwrap())
        }).clone()
}
pub async fn ai_chat(prompt: String, system: String, sender: &mut SplitSink<WebSocket, Message>) -> anyhow::Result<()> {
    // use shared bundle (device + tokenizer + weights), but build a fresh model per session
    let bundle = MODEL_BUNDLE
        .as_ref()
        .as_ref()
        .map_err(|e| anyhow::anyhow!("Model init failed: {e}"))?
        .clone();

    let device = bundle.device.clone();
    let tokenizer = bundle.tokenizer.clone();

    // Build a per-session model with its own KV-cache (isolates sessions)
    let mut model = candle_transformers::models::phi3::Model::new(&bundle.config, bundle.vb.clone())?;

    // A tiny, clean prompt for Phi-3 Instruct.
    let prompt = format!("<|system|>\n{system}<|end|>\n<|user|>\n{prompt}<|end|>\n<|assistant|>");

    // Encode the prompt.
    let encoded = tokenizer.encode(prompt, true).map_err(E::msg)?;
    let mut tokens = encoded.get_ids().to_vec();

    // Sampling settings (simple defaults).
    let mut sampler = LogitsProcessor::new(299792458, Some(0.7), Some(0.9));
    let max_new_tokens = 1024usize;
    let eos_token = tokenizer
        .token_to_id("<|endoftext|>")
        .or_else(|| tokenizer.token_to_id("<|end|>"));

    use std::io::Write;
    let mut rendered_text = tokenizer.decode(&tokens, true).map_err(E::msg)?;
    println!("{}", rendered_text);
    std::io::stdout().flush().ok();

    // Correct KV-cache tracking per session
    let mut kv_pos = 0usize;
    for step in 0..max_new_tokens {
        let (start, fed_len) = if step == 0 { (0, tokens.len()) } else { (tokens.len().saturating_sub(1), 1) };
        let input = Tensor::new(&tokens[start..], &*device)?.unsqueeze(0)?;

        let pos = kv_pos;

        let logits_view = model.forward(&input, pos)?.i((.., 0, ..))?;
        let logits_f32 = logits_view.squeeze(0)?.to_dtype(candle_core::DType::F32)?;
        let next_id = sampler.sample(&logits_f32)?;

        tokens.push(next_id);

        let new_text = tokenizer.decode(&tokens, true).map_err(E::msg)?;
        if let Some(delta) = new_text.strip_prefix(&rendered_text) {
            if !delta.is_empty() {
                sender.send(Message::text(delta)).await?;
            }
            rendered_text = new_text;
        } else {
            let prefix_len = common_prefix_len(&rendered_text, &new_text);
            let delta = &new_text[prefix_len..];
            if !delta.is_empty() {
                sender.send(Message::text(delta)).await?;
            }
            rendered_text = new_text;
        }

        if let Some(eos) = eos_token {
            if next_id == eos {
                break;
            }
        }

        kv_pos += fed_len;
        tokio::task::yield_now().await;
    }

    println!();
    Ok(())
}

