use log::info;
use std::sync::{Arc, LazyLock};
use std::path::PathBuf;
use candle_core::DType;
use candle_nn::VarBuilder;
use candle_transformers::models::phi3::Config as Phi3Config;
use tokenizers::Tokenizer;
use hf_hub::api::sync::Api;
use hf_hub::{Repo, RepoType};
use tokio::sync::Mutex;
use candle_transformers::models::phi3::Model as Phi3;

/// Cached model data to avoid repeated downloads
#[derive(Debug)]
pub struct ModelCache {
    pub tokenizer: Tokenizer,
    pub config: Phi3Config,
    pub weight_files: Vec<PathBuf>,
}

/// Initialize model cache by downloading files once
fn init_model_cache() -> anyhow::Result<ModelCache> {
    info!("Initializing model cache - downloading files once...");
    
    // Download model files from the Hub
    let api = Api::new()?;
    let repo = api.repo(Repo::new(
        "microsoft/Phi-3-mini-4k-instruct".to_string(),
        RepoType::Model,
    ));

    let tokenizer_file = repo.get("tokenizer.json")?;
    let config_file = repo.get("config.json")?;
    let weight_files = get_safetensors_files(&repo)?;

    // Load tokenizer and model config
    let tokenizer = Tokenizer::from_file(tokenizer_file).map_err(anyhow::Error::msg)?;
    let config: Phi3Config = serde_json::from_str(&std::fs::read_to_string(config_file)?)?;

    info!("Model cache initialized successfully!");
    
    Ok(ModelCache {
        tokenizer,
        config,
        weight_files,
    })
}

/// Global lazy-initialized model cache
pub static MODEL_CACHE: LazyLock<Result<ModelCache, anyhow::Error>> = LazyLock::new(|| {
    init_model_cache()
});

pub fn select_device() -> anyhow::Result<candle_core::Device> {
    #[cfg(target_os = "macos")]
    {
        match candle_core::Device::new_metal(0) {
            Ok(d) => {
                info!("Using device: {:?}", d); // Metal on macOS
                return Ok(d);
            }
            Err(e) => {
                info!("Metal unavailable on macOS: {e}");
            }
        }
    }
    let d = candle_core::Device::cuda_if_available(0).unwrap_or(candle_core::Device::Cpu);
    Ok(d)
}

pub fn common_prefix_len(a: &str, b: &str) -> usize {
    let mut len = 0usize;
    let mut it1 = a.chars();
    let mut it2 = b.chars();
    loop {
        match (it1.next(), it2.next()) {
            (Some(c1), Some(c2)) if c1 == c2 => {
                len += c1.len_utf8();
            }
            _ => break,
        }
    }
    len
}

pub fn get_safetensors_files(repo: &hf_hub::api::sync::ApiRepo) -> anyhow::Result<Vec<std::path::PathBuf>> {
    // This index file lists all the other weight files.
    let index_file = repo.get("model.safetensors.index.json")?;
    let index_contents = std::fs::read_to_string(index_file)?;
    let json: serde_json::Value = serde_json::from_str(&index_contents)?;

    let weight_map = json["weight_map"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("no weight map in index.json"))?;

    let mut safetensors_files = std::collections::HashSet::new();
    for file in weight_map.values() {
        if let Some(s) = file.as_str() {
            safetensors_files.insert(s.to_string());
        }
    }

    info!("- Downloading safetensors files...");
    safetensors_files
        .into_iter()
        .map(|f| repo.get(&f).map_err(anyhow::Error::from))
        .collect()
}


pub struct ModelBundle {
    pub device: Arc<candle_core::Device>,
    pub tokenizer: Arc<Tokenizer>,
    // REPLACED: keep a reusable VarBuilder + Config to build isolated models per session
    pub dtype: DType,
    pub vb: Arc<VarBuilder<'static>>,
    pub config: Arc<Phi3Config>,
}
// ... existing code ...
pub static MODEL_BUNDLE: LazyLock<anyhow::Result<Arc<ModelBundle>>> = LazyLock::new(|| {
    let device = Arc::new(select_device()?);

    // Reuse downloaded artifacts
    let cache = MODEL_CACHE.as_ref().clone().map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let tokenizer = Arc::new(cache.clone().tokenizer.clone());

    // Prepare shared builder from mmap'ed weights once
    let dtype: DType = device.bf16_default_to_f32();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&cache.weight_files, dtype, &device)? };

    Ok(Arc::new(ModelBundle {
        device,
        tokenizer,
        dtype,
        vb: Arc::new(vb),
        config: Arc::new(cache.config),
    }))
});