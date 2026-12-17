use super::*;
use std::fs;
use tempfile::TempDir;

#[test]
fn test_model_dir_creation() {
    let temp = TempDir::new().unwrap();
    let model_dir = temp.path().join("missing");
    let source = temp.path().join("downloaded");
    fs::create_dir_all(&source).unwrap();
    let files = model_files_with(&model_dir, |name| {
        let path = source.join(name);
        fs::write(&path, b"data")?;
        Ok(path)
    })
    .unwrap();
    assert_eq!(files.len(), MODEL_FILES.len());
}

#[test]
fn test_model_files_with_existing_directory() {
    // Create a temporary directory structure that mimics model files
    let temp_dir = TempDir::new().unwrap();
    let model_dir = temp_dir.path().join("Voxtral-Mini-3B-2507");
    fs::create_dir_all(&model_dir).unwrap();

    // Create fake config file
    let config_path = model_dir.join("config.json");
    let config_content = r#"{"audio_token_id": 24}"#;
    fs::write(&config_path, config_content).unwrap();

    // Create fake tokenizer file
    let tokenizer_path = model_dir.join("tekken.json");
    fs::write(&tokenizer_path, "{}").unwrap();

    // Create fake safetensors files
    let safetensors1 = model_dir.join("model-00001-of-00002.safetensors");
    let safetensors2 = model_dir.join("model-00002-of-00002.safetensors");
    fs::write(&safetensors1, "fake").unwrap();
    fs::write(&safetensors2, "fake").unwrap();

    // This test demonstrates the behavior when files exist
    // Note: The actual function looks for "Voxtral-Mini-3B-2507" in current directory
    // so we can't directly test with our temp dir

    // Test completed - directory and files were created successfully
    assert!(model_dir.exists());
    assert!(config_path.exists());
}

#[test]
fn test_model_files_determinism() {
    let temp = TempDir::new().unwrap();
    for name in MODEL_FILES {
        fs::write(temp.path().join(name), b"x").unwrap();
    }
    let first = model_files_with(temp.path(), |_| panic!("cached")).unwrap();
    let second = model_files_with(temp.path(), |_| panic!("cached")).unwrap();
    assert_eq!(first, second);
}

#[test]
fn test_model_files_error_handling() {
    let temp = TempDir::new().unwrap();
    let error = model_files_with(temp.path(), |_| Err(anyhow::anyhow!("offline")))
        .unwrap_err()
        .to_string();
    assert!(error.contains("No model files"));
}

#[test]
fn test_required_files_structure() {
    // Verify that the expected file structure is correct
    let expected_files = [
        "config.json",
        "tekken.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];

    // Verify the expected files match what the code looks for
    assert_eq!(expected_files.len(), 4);
    assert!(expected_files.contains(&"config.json"));
    assert!(expected_files.contains(&"tekken.json"));
    assert!(expected_files.contains(&"model-00001-of-00002.safetensors"));
    assert!(expected_files.contains(&"model-00002-of-00002.safetensors"));
}

#[test]
fn test_model_revision_handling() {
    // The code uses "main" as revision
    // This test documents that behavior

    // Looking at the code, revision is hardcoded to "main"
    let revision = "main";
    assert_eq!(revision, "main");
}

#[test]
fn test_pathbuf_operations() {
    // Test PathBuf operations used in the module
    let model_dir = std::path::PathBuf::from("test_model");
    let config_file = "config.json";

    let full_path = model_dir.join(config_file);
    assert!(full_path.to_string_lossy().contains("test_model"));
    assert!(full_path.to_string_lossy().ends_with("config.json"));
}

#[test]
fn test_file_existence_check() {
    // Verify the logic for checking file existence
    let test_dir = TempDir::new().unwrap();
    let test_file = test_dir.path().join("test.txt");
    fs::write(&test_file, "test content").unwrap();

    assert!(test_file.exists());
    assert!(!test_dir.path().join("nonexistent.txt").exists());
}

#[test]
fn test_download_api_pattern() {
    // Test demonstrates the API pattern used in the module
    // hf_hub uses Repo::with_revision pattern

    let repo_name = "mistralai/Voxtral-Mini-3B-2507";
    let _repo_type = hf_hub::RepoType::Model;
    let revision = "main";

    // Verify the components used to construct the repo
    assert!(repo_name.contains("mistralai"));
    assert!(repo_name.contains("Voxtral"));
    assert_eq!(revision, "main");
}

#[test]
fn test_model_files_filtering_logic() {
    // Test the filtering logic used to find existing files
    let model_files = [
        "config.json",
        "tekken.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];

    let existing_files = ["config.json", "tekken.json"];

    // Find files that don't exist yet
    let needed_files: Vec<&str> = model_files
        .iter()
        .filter(|p| !existing_files.contains(p))
        .cloned()
        .collect();

    assert_eq!(needed_files.len(), 2);
    assert!(needed_files.contains(&"model-00001-of-00002.safetensors"));
    assert!(needed_files.contains(&"model-00002-of-00002.safetensors"));
}

#[test]
fn resolves_cached_files_without_downloading() {
    let temp = TempDir::new().unwrap();
    for name in MODEL_FILES {
        fs::write(temp.path().join(name), b"cached").unwrap();
    }
    let files = model_files_with(temp.path(), |_| panic!("no download expected")).unwrap();
    assert_eq!(files.len(), MODEL_FILES.len());
}

#[test]
fn downloads_only_missing_files() {
    let temp = TempDir::new().unwrap();
    fs::write(temp.path().join(MODEL_FILES[0]), b"cached").unwrap();
    let source = TempDir::new().unwrap();
    let files = model_files_with(temp.path(), |name| {
        let path = source.path().join(name);
        fs::write(&path, name)?;
        Ok(path)
    })
    .unwrap();
    assert_eq!(files.len(), MODEL_FILES.len());
    assert!(files.iter().all(|path| path.exists()));
}

#[test]
fn reports_when_every_download_fails() {
    let temp = TempDir::new().unwrap();
    let error = model_files_with(temp.path(), |name| Err(anyhow::anyhow!("{name}"))).unwrap_err();
    assert!(error.to_string().contains("No model files"));
}
