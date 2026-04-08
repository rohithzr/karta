//! LOCOMO benchmark harness — long-term conversational memory evaluation.
//!
//! Dataset: Maharana et al., "LoCoMo: Long-Context Conversational Memory", ACL 2024
//!          https://github.com/snap-research/locomo
//!
//! Preprocessed to JSON via data/convert_locomo.py
//!
//! ## Methodology
//!
//! **Primary metric: Token-F1** (official LOCOMO metric from the paper).
//!   Tokenizes both predicted and reference answers, computes precision/recall/F1
//!   over the token sets. This is the metric used in all LOCOMO paper tables.
//!
//! **Secondary metric: LLM-as-judge** (binary 0/1).
//!   Provides a complementary semantic signal — token-F1 can miss paraphrases,
//!   while LLM-judge catches them but is non-deterministic.
//!
//! **Adversarial handling**: For adversarial questions, the LLM judge also checks
//! that the system did NOT produce the adversarial (wrong) answer. Token-F1 is
//! computed against the correct answer only.
//!
//! ## 5 Question Categories
//!   1. single_hop    — factual recall from one turn
//!   2. multi_hop     — requires combining info across turns
//!   3. temporal      — time-based reasoning (dates, ordering)
//!   4. open_domain   — commonsense / open-ended
//!   5. adversarial   — deliberately misleading questions
//!
//! ## Configuration
//!
//! All BEAM-style env vars (K_EPISODE, K_RERANKER, etc.) are supported.
//! Additional LOCOMO-specific vars:
//!   LOCOMO_DATASET_PATH     — path to locomo.json (default: data/locomo.json)
//!   LOCOMO_SKIP_INGEST      — "1" to reuse existing ingested data
//!   LOCOMO_DATA_SUFFIX      — specific suffix for reuse
//!   LOCOMO_CONV_INDEX       — which conversation to run in _single mode (default: 0)
//!   LOCOMO_QUERY_CONCURRENCY — parallel query limit (default: 3)
//!   LOCOMO_CONCURRENCY      — parallel conversation limit for _full (default: 2)
//!   LOCOMO_RUN_ID           — run identifier for JSONL debug files
//!   LOCOMO_DEBUG_PATH       — override JSONL debug file path
//!   K_EXPERIMENT            — experiment label logged in config output
//!
//! ## Running
//!
//! Run single:  cargo test --test locomo locomo_single -- --ignored --nocapture
//! Run full:    cargo test --test locomo locomo_full   -- --ignored --nocapture

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use karta_core::config::KartaConfig;
use karta_core::note::AskResult;
use karta_core::Karta;

// ---------------------------------------------------------------------------
// Data model (mirrors output of data/convert_locomo.py)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(serde::Deserialize, Clone)]
struct LocomoDataset {
    benchmark: String,
    num_conversations: usize,
    total_questions: usize,
    total_messages: usize,
    conversations: Vec<LocomoConversation>,
}

#[derive(serde::Deserialize, Clone)]
struct LocomoConversation {
    id: String,
    speaker_a: String,
    speaker_b: String,
    num_sessions: usize,
    messages: Vec<LocomoMessage>,
    questions: Vec<LocomoQuestion>,
}

#[allow(dead_code)]
#[derive(serde::Deserialize, Clone)]
struct LocomoMessage {
    speaker: String,
    text: String,
    dia_id: String,
    session_index: usize,
    timestamp: String,
}

#[allow(dead_code)]
#[derive(serde::Deserialize, Clone)]
struct LocomoQuestion {
    question: String,
    #[serde(deserialize_with = "deserialize_string_or_number")]
    answer: String,
    category: String,
    category_id: u32,
    evidence: Vec<String>,
    #[serde(default)]
    adversarial_answer: Option<String>,
}

fn deserialize_string_or_number<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de;
    struct StringOrNumber;
    impl<'de> de::Visitor<'de> for StringOrNumber {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("string or number")
        }
        fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
        fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<String, E> {
            Ok(v)
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
        fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
    }
    deserializer.deserialize_any(StringOrNumber)
}

// ---------------------------------------------------------------------------
// Token-F1 scoring (official LOCOMO metric)
// ---------------------------------------------------------------------------

/// Tokenize a string for token-F1 computation.
/// Lowercases, splits on whitespace and punctuation boundaries, removes
/// stop words and single-character tokens (following LOCOMO's token-F1).
fn tokenize(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    // Split on whitespace and common punctuation, keeping word tokens
    let tokens: Vec<String> = lower
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'))
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect();

    // Remove common English stop words (standard NLTK stop words used by LOCOMO)
    let stop_words: HashSet<&str> = [
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
        "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
        "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
        "about", "against", "between", "through", "during", "before", "after", "above",
        "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "both", "each", "few", "more", "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
        "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
        "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
        "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
        "won", "wouldn",
    ]
    .iter()
    .copied()
    .collect();

    tokens
        .into_iter()
        .filter(|t| t.len() > 1 && !stop_words.contains(t.as_str()))
        .collect()
}

/// Compute token-level F1 score between predicted and reference answers.
/// Returns (precision, recall, f1).
fn token_f1(predicted: &str, reference: &str) -> (f64, f64, f64) {
    let pred_tokens = tokenize(predicted);
    let ref_tokens = tokenize(reference);

    if pred_tokens.is_empty() && ref_tokens.is_empty() {
        return (1.0, 1.0, 1.0);
    }
    if pred_tokens.is_empty() || ref_tokens.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let pred_set: HashSet<&str> = pred_tokens.iter().map(|s| s.as_str()).collect();
    let ref_set: HashSet<&str> = ref_tokens.iter().map(|s| s.as_str()).collect();

    let intersection = pred_set.intersection(&ref_set).count() as f64;
    let precision = intersection / pred_set.len() as f64;
    let recall = intersection / ref_set.len() as f64;

    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };

    (precision, recall, f1)
}

/// Compute BLEU-1 (unigram precision with brevity penalty).
fn bleu1(predicted: &str, reference: &str) -> f64 {
    let pred_tokens = tokenize(predicted);
    let ref_tokens = tokenize(reference);

    if pred_tokens.is_empty() || ref_tokens.is_empty() {
        return 0.0;
    }

    // Count unigram matches
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for t in &ref_tokens {
        *ref_counts.entry(t.as_str()).or_insert(0) += 1;
    }

    let mut matches = 0usize;
    let mut pred_counts: HashMap<&str, usize> = HashMap::new();
    for t in &pred_tokens {
        let count = pred_counts.entry(t.as_str()).or_insert(0);
        let ref_count = ref_counts.get(t.as_str()).copied().unwrap_or(0);
        if *count < ref_count {
            matches += 1;
        }
        *count += 1;
    }

    let precision = matches as f64 / pred_tokens.len() as f64;

    // Brevity penalty
    let bp = if pred_tokens.len() < ref_tokens.len() {
        (1.0 - ref_tokens.len() as f64 / pred_tokens.len() as f64).exp()
    } else {
        1.0
    };

    bp * precision
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_dataset(path: &str) -> LocomoDataset {
    let data = std::fs::read_to_string(path).unwrap_or_else(|_| {
        panic!(
            "Cannot read {}. Download the raw data and run:\n  \
             curl -L https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
             -o data/locomo10_raw.json\n  \
             python3 data/convert_locomo.py data/locomo10_raw.json data/locomo.json",
            path
        )
    });
    serde_json::from_str(&data).expect("Invalid JSON in LOCOMO dataset")
}

fn safe_truncate(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_bool(key: &str, default: bool) -> bool {
    std::env::var(key)
        .ok()
        .map(|s| s == "1" || s == "true")
        .unwrap_or(default)
}
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn apply_config_env(config: &mut KartaConfig) {
    config.episode.enabled = env_bool("K_EPISODE", true);
    config.read.episode_retrieval_enabled = env_bool("K_EPISODE_RETRIEVAL", true);
    config.read.graph_weight = env_f32("K_GRAPH_WEIGHT", 0.0);
    config.read.foresight_boost = env_f32("K_FORESIGHT_BOOST", 0.1);
    config.read.max_episode_drilldowns = env_usize("K_MAX_DRILLDOWNS", 3);
    config.read.max_notes_per_episode = env_usize("K_MAX_NOTES_EPISODE", 10);
    config.read.episode_drilldown_min_score = env_f32("K_DRILLDOWN_MIN", 0.25);
    config.read.recency_weight = env_f32("K_RECENCY_WEIGHT", 0.15);
    config.read.summarization_top_k_multiplier = env_usize("K_SUMM_TOPK_MULT", 3);
    config.reranker.enabled = env_bool("K_RERANKER", true);
    config.reranker.abstention_threshold = env_f32("K_ABSTENTION_THRESH", 0.01);
    config.reranker.max_rerank = env_usize("K_MAX_RERANK", 20);
    config.write.foresight_default_ttl_days = env_usize("K_FORESIGHT_TTL", 90) as i64;
    config.write.extract_atomic_facts = env_bool("K_EXTRACT_FACTS", true);
    config.read.fact_retrieval_enabled = env_bool("K_FACT_RETRIEVAL", true);
    config.read.fact_match_boost = env_f32("K_FACT_BOOST", 0.1);

    let exp = std::env::var("K_EXPERIMENT").unwrap_or_else(|_| "default".to_string());
    println!(
        "  Config [{}]: episode={}, ep_retrieval={}, graph={}, foresight={}, reranker={}, abstention={}",
        exp,
        config.episode.enabled,
        config.read.episode_retrieval_enabled,
        config.read.graph_weight,
        config.read.foresight_boost,
        config.reranker.enabled,
        config.reranker.abstention_threshold
    );
}

/// Parse LOCOMO timestamps like "1:56 pm on 8 May, 2023" into DateTime<Utc>.
fn parse_locomo_timestamp(ts: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    use chrono::NaiveDateTime;

    let ts = ts.trim();
    if ts.is_empty() {
        return None;
    }

    // "1:56 pm on 8 May, 2023" → try extracting date part after "on "
    if let Some(date_part) = ts.split(" on ").nth(1) {
        let time_part = ts.split(" on ").next().unwrap_or("12:00 pm");

        // Normalize: "8 May, 2023" → "8 May 2023"
        let date_clean = date_part.replace(',', "");

        // Try "H:MM am/pm" + "D Month YYYY"
        let combined = format!("{} {}", time_part, date_clean);
        if let Ok(dt) = NaiveDateTime::parse_from_str(&combined, "%I:%M %p %d %B %Y") {
            return Some(dt.and_utc());
        }
        if let Ok(dt) = NaiveDateTime::parse_from_str(&combined, "%I:%M %P %d %B %Y") {
            return Some(dt.and_utc());
        }

        // Fallback: just parse date
        let date_clean2 = date_clean.trim();
        if let Ok(d) = chrono::NaiveDate::parse_from_str(date_clean2, "%d %B %Y") {
            return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
        }
    }

    // Try ISO and other common formats
    if let Ok(d) = chrono::NaiveDate::parse_from_str(ts, "%Y-%m-%d") {
        return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
    }

    None
}

/// Find the most recently created data dir for a conversation.
fn find_latest_data_dir(conv_id: &str) -> Option<String> {
    if let Ok(suffix) = std::env::var("LOCOMO_DATA_SUFFIX") {
        let path = format!("/tmp/karta-locomo-{}-{}", conv_id, suffix);
        if std::path::Path::new(&path).is_dir() {
            return Some(path);
        }
    }

    let mut dirs: Vec<_> = std::fs::read_dir("/tmp")
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(&format!("karta-locomo-{}-", conv_id))
                && e.path().is_dir()
        })
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            let created = meta.created().ok().or_else(|| meta.modified().ok())?;
            let lance_path = e.path().join("lance/notes.lance/data");
            if lance_path.exists() {
                Some((e.path().to_string_lossy().to_string(), created))
            } else {
                None
            }
        })
        .collect();
    dirs.sort_by(|a, b| b.1.cmp(&a.1));
    dirs.into_iter().next().map(|(path, _)| path)
}

async fn create_karta(conv_id: &str) -> Karta {
    let skip_ingest = env_bool("LOCOMO_SKIP_INGEST", false);

    if skip_ingest {
        if let Some(existing_dir) = find_latest_data_dir(conv_id) {
            println!("  Reusing data dir: {}", existing_dir);
            let mut config = KartaConfig::default();
            config.storage.data_dir = existing_dir;
            apply_config_env(&mut config);
            return Karta::with_defaults(config)
                .await
                .expect("Failed to open existing Karta data dir");
        } else {
            panic!(
                "LOCOMO_SKIP_INGEST=true but no data dir found for conv {}",
                conv_id
            );
        }
    }

    let suffix = uuid::Uuid::new_v4().to_string()[..8].to_string();
    let data_dir = format!("/tmp/karta-locomo-{}-{}", conv_id, suffix);
    let _ = std::fs::remove_dir_all(&data_dir);

    let mut config = KartaConfig::default();
    config.storage.data_dir = data_dir;
    apply_config_env(&mut config);

    Karta::with_defaults(config)
        .await
        .expect("Failed to create Karta — check .env credentials")
}

// ---------------------------------------------------------------------------
// LLM-as-judge (secondary metric)
// ---------------------------------------------------------------------------

async fn llm_judge(
    karta: &Karta,
    question: &str,
    system_answer: &str,
    reference_answer: &str,
    adversarial_answer: Option<&str>,
) -> f64 {
    use karta_core::llm::{ChatMessage, GenConfig, Role};

    let adversarial_clause = match adversarial_answer {
        Some(adv) => format!(
            "\n\nIMPORTANT: This is an adversarial question. The WRONG answer \
             that a naive system might give is: \"{}\". If the LLM response \
             matches or is close to this wrong answer, score it 0. Only score 1 \
             if the response correctly avoids this trap and matches the reference.",
            adv
        ),
        None => String::new(),
    };

    let messages = vec![
        ChatMessage {
            role: Role::System,
            content: "You are a strict evaluation judge for a conversational memory system. \
                Score whether the system's answer is correct given a reference answer. \
                Respond with JSON only: {\"score\": 1} if the answer is substantively \
                correct (captures the key facts from the reference), {\"score\": 0} if not. \
                Be strict — vague or partially correct answers score 0."
                .to_string(),
        },
        ChatMessage {
            role: Role::User,
            content: format!(
                "Question: {}\n\n\
                 Reference Answer: {}\n\n\
                 System Response: {}{}\n\n\
                 Is the system response correct? Respond with JSON: {{\"score\": 0 or 1}}",
                question,
                reference_answer,
                safe_truncate(system_answer, 3000),
                adversarial_clause,
            ),
        },
    ];

    let config = GenConfig {
        max_tokens: 64,
        temperature: 0.0,
        json_mode: true,
        json_schema: None,
    };

    match karta.llm_chat(&messages, &config).await {
        Ok(response) => {
            let parsed: serde_json::Value =
                serde_json::from_str(&response.content).unwrap_or_default();
            parsed["score"].as_f64().unwrap_or(0.0)
        }
        Err(e) => {
            eprintln!("    Judge error: {}", e);
            0.0
        }
    }
}

/// LLM-as-judge (Arc version for parallel execution).
async fn llm_judge_arc(
    karta: &Arc<Karta>,
    question: &str,
    system_answer: &str,
    reference_answer: &str,
    adversarial_answer: Option<&str>,
) -> f64 {
    llm_judge(
        karta.as_ref(),
        question,
        system_answer,
        reference_answer,
        adversarial_answer,
    )
    .await
}

// ---------------------------------------------------------------------------
// Per-conversation evaluation
// ---------------------------------------------------------------------------

/// Results for a single conversation.
struct ConvResult {
    conv_id: String,
    questions_asked: usize,
    /// Token-F1 scores per category: (sum_f1, count)
    category_f1: HashMap<String, (f64, usize)>,
    /// LLM judge scores per category: (passed, total)
    category_judge: HashMap<String, (usize, usize)>,
    /// BLEU-1 scores per category: (sum_bleu, count)
    category_bleu: HashMap<String, (f64, usize)>,
    ingest_ms: u128,
    dream_ms: u128,
    query_ms: u128,
}

async fn eval_conversation(conv: &LocomoConversation) -> ConvResult {
    println!("\n{}", "=".repeat(70));
    println!(
        "LOCOMO — Conv {} ({} & {}): {} sessions, {} msgs, {} questions",
        conv.id,
        conv.speaker_a,
        conv.speaker_b,
        conv.num_sessions,
        conv.messages.len(),
        conv.questions.len(),
    );
    println!("{}", "=".repeat(70));

    let karta = create_karta(&conv.id).await;
    let skip_ingest = env_bool("LOCOMO_SKIP_INGEST", false);

    // --- Ingest phase ---
    let ingest_start = Instant::now();

    if skip_ingest {
        let note_count = karta.note_count().await.unwrap_or(0);
        println!("  Skip ingest: reusing {} existing notes", note_count);
    } else {
        let mut ingested = 0;
        let mut ingest_errors = 0;
        let mut last_session_index = 0usize;

        for (i, msg) in conv.messages.iter().enumerate() {
            if msg.text.trim().is_empty() {
                continue;
            }

            // Track session boundaries
            if msg.session_index != last_session_index {
                last_session_index = msg.session_index;
            }
            let session_id = format!("session-{}", msg.session_index);

            // Parse LOCOMO timestamp for source_timestamp
            let source_timestamp = parse_locomo_timestamp(&msg.timestamp);

            // Prefix with timestamp and speaker for context
            let content = if msg.timestamp.is_empty() {
                format!("{}: {}", msg.speaker, msg.text)
            } else {
                format!("[{}] {}: {}", msg.timestamp, msg.speaker, msg.text)
            };

            match karta
                .add_note_with_metadata(&content, &session_id, Some(i as u32), source_timestamp)
                .await
            {
                Ok(note) => {
                    ingested += 1;
                    if (i + 1) % 25 == 0 || i == 0 {
                        println!(
                            "  Ingested {}/{} notes ({} links)",
                            i + 1,
                            conv.messages.len(),
                            note.links.len()
                        );
                    }
                }
                Err(e) => {
                    ingest_errors += 1;
                    if ingest_errors <= 3 {
                        eprintln!("  WARN: Note {} failed: {}", i + 1, e);
                    }
                }
            }
        }

        let ingest_ms = ingest_start.elapsed().as_millis();
        println!(
            "  Ingested {} notes in {:.1}s ({:.1}s/note, {} errors)",
            ingested,
            ingest_ms as f64 / 1000.0,
            ingest_ms as f64 / 1000.0 / ingested.max(1) as f64,
            ingest_errors
        );
    }
    let ingest_ms = ingest_start.elapsed().as_millis();

    // --- Dream phase ---
    let dream_start = Instant::now();
    if !skip_ingest {
        match karta.run_dreaming("locomo", &conv.id).await {
            Ok(run) => {
                println!(
                    "  Dreaming: {} attempted, {} written ({:.1}s)",
                    run.dreams_attempted,
                    run.dreams_written,
                    dream_start.elapsed().as_millis() as f64 / 1000.0
                );
            }
            Err(e) => eprintln!("  Dreaming failed: {}", e),
        }
    }
    let dream_ms = dream_start.elapsed().as_millis();

    // --- Query phase (parallelized) ---
    let karta = Arc::new(karta);
    let query_start = Instant::now();

    // JSONL debug log setup
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let results_dir = repo_root.join(".results");
    let _ = std::fs::create_dir_all(&results_dir);
    let run_ts = std::env::var("LOCOMO_RUN_ID").unwrap_or_else(|_| {
        chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string()
    });
    let debug_path = std::env::var("LOCOMO_DEBUG_PATH").unwrap_or_else(|_| {
        results_dir
            .join(format!("locomo-debug-{}-{}.jsonl", conv.id, run_ts))
            .to_string_lossy()
            .to_string()
    });

    // Phase 1: Ask questions with bounded concurrency
    let query_concurrency: usize = env_usize("LOCOMO_QUERY_CONCURRENCY", 3);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(query_concurrency));
    let mut ask_handles = Vec::new();

    for (qi, q) in conv.questions.iter().enumerate() {
        let karta_ref = Arc::clone(&karta);
        let sem = Arc::clone(&semaphore);
        let question = q.question.clone();
        ask_handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await.unwrap();
            let start = Instant::now();
            let result = karta_ref.ask(&question, 5).await;
            let ms = start.elapsed().as_millis();
            (qi, result, ms)
        }));
    }

    // Collect ask results
    let mut ask_results: Vec<(usize, Option<AskResult>, u128)> = Vec::new();
    for handle in ask_handles {
        match handle.await {
            Ok((qi, Ok(result), ms)) => ask_results.push((qi, Some(result), ms)),
            Ok((qi, Err(e), ms)) => {
                eprintln!("  Query {} failed: {}", qi + 1, e);
                ask_results.push((qi, None, ms));
            }
            Err(e) => eprintln!("  Task panicked: {}", e),
        }
    }
    ask_results.sort_by_key(|(qi, _, _)| *qi);

    // Phase 2: LLM judge in parallel for all answered questions
    let mut judge_handles = Vec::new();
    for (qi, ask_result, _) in &ask_results {
        let qi = *qi;
        let q = &conv.questions[qi];
        let answer = match ask_result {
            Some(r) => r.answer.clone(),
            None => continue,
        };

        let karta_ref = Arc::clone(&karta);
        let question = q.question.clone();
        let ref_answer = q.answer.clone();
        let adv_answer = q.adversarial_answer.clone();
        judge_handles.push(tokio::spawn(async move {
            let score = llm_judge_arc(
                &karta_ref,
                &question,
                &answer,
                &ref_answer,
                adv_answer.as_deref(),
            )
            .await;
            (qi, score)
        }));
    }

    // Collect judge results
    let mut judge_scores: HashMap<usize, f64> = HashMap::new();
    for handle in judge_handles {
        match handle.await {
            Ok((qi, score)) => {
                judge_scores.insert(qi, score);
            }
            Err(e) => eprintln!("  Judge task panicked: {}", e),
        }
    }

    // Phase 3: Aggregate scores (sequential for consistent logging)
    let mut category_f1: HashMap<String, (f64, usize)> = HashMap::new();
    let mut category_judge: HashMap<String, (usize, usize)> = HashMap::new();
    let mut category_bleu: HashMap<String, (f64, usize)> = HashMap::new();
    let mut debug_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&debug_path)
        .ok();

    for (qi, ask_result, query_ms) in &ask_results {
        let q = &conv.questions[*qi];
        let ask_result = match ask_result {
            Some(r) => r,
            None => continue,
        };
        let answer = &ask_result.answer;

        // Token-F1 (primary metric)
        let (precision, recall, f1) = token_f1(answer, &q.answer);
        let b1 = bleu1(answer, &q.answer);
        let judge_score = judge_scores.get(qi).copied().unwrap_or(0.0);

        // Accumulate per-category
        let f1_entry = category_f1.entry(q.category.clone()).or_insert((0.0, 0));
        f1_entry.0 += f1;
        f1_entry.1 += 1;

        let bleu_entry = category_bleu.entry(q.category.clone()).or_insert((0.0, 0));
        bleu_entry.0 += b1;
        bleu_entry.1 += 1;

        let judge_entry = category_judge.entry(q.category.clone()).or_insert((0, 0));
        judge_entry.1 += 1;
        if judge_score >= 0.5 {
            judge_entry.0 += 1;
        }

        // Logging
        let judge_label = if judge_score >= 0.5 { "PASS" } else { "FAIL" };
        println!(
            "\n  [{}] Q{}: {}",
            q.category,
            qi + 1,
            safe_truncate(&q.question, 80)
        );
        println!("  Ref: {}", safe_truncate(&q.answer, 120));
        println!(
            "  Sys ({:.1}s): {}",
            *query_ms as f64 / 1000.0,
            safe_truncate(answer, 200)
        );
        println!(
            "    Token-F1={:.3} (P={:.3} R={:.3}) BLEU-1={:.3} Judge=[{}]",
            f1, precision, recall, b1, judge_label
        );

        // Write JSONL debug line
        if let Some(ref mut file) = debug_file {
            use std::io::Write;
            let debug_entry = serde_json::json!({
                "conv_id": conv.id,
                "q_index": qi,
                "category": q.category,
                "question": q.question,
                "reference_answer": q.answer,
                "adversarial_answer": q.adversarial_answer,
                "system_answer": answer,
                "query_mode": ask_result.query_mode,
                "notes_used": ask_result.notes_used,
                "note_ids": ask_result.note_ids,
                "reranker_best_score": ask_result.reranker_best_score,
                "token_f1": f1,
                "token_precision": precision,
                "token_recall": recall,
                "bleu1": b1,
                "llm_judge": judge_score,
                "query_time_ms": query_ms,
            });
            let _ = writeln!(file, "{}", debug_entry);
        }
    }

    let query_ms = query_start.elapsed().as_millis();

    ConvResult {
        conv_id: conv.id.clone(),
        questions_asked: conv.questions.len(),
        category_f1,
        category_judge,
        category_bleu,
        ingest_ms,
        dream_ms,
        query_ms,
    }
}

// ---------------------------------------------------------------------------
// Report printing
// ---------------------------------------------------------------------------

const CATEGORY_ORDER: [&str; 5] = [
    "single_hop",
    "multi_hop",
    "temporal",
    "open_domain",
    "adversarial",
];

fn print_results_table(
    header: &str,
    f1_scores: &HashMap<String, (f64, usize)>,
    bleu_scores: &HashMap<String, (f64, usize)>,
    judge_scores: &HashMap<String, (usize, usize)>,
) {
    println!("\n{}", "=".repeat(78));
    println!("{}", header);
    println!("{}", "=".repeat(78));

    // Compute overall totals
    let total_f1: f64 = f1_scores.values().map(|(s, _)| s).sum();
    let total_f1_count: usize = f1_scores.values().map(|(_, c)| c).sum();
    let total_bleu: f64 = bleu_scores.values().map(|(s, _)| s).sum();
    let total_bleu_count: usize = bleu_scores.values().map(|(_, c)| c).sum();
    let total_judge_pass: usize = judge_scores.values().map(|(p, _)| p).sum();
    let total_judge_count: usize = judge_scores.values().map(|(_, t)| t).sum();

    let overall_f1 = if total_f1_count > 0 {
        total_f1 / total_f1_count as f64
    } else {
        0.0
    };
    let overall_bleu = if total_bleu_count > 0 {
        total_bleu / total_bleu_count as f64
    } else {
        0.0
    };
    let overall_judge = if total_judge_count > 0 {
        total_judge_pass as f64 / total_judge_count as f64
    } else {
        0.0
    };

    println!(
        "  Overall: Token-F1={:.3} ({} qs) BLEU-1={:.3} Judge={:.1}% ({}/{})",
        overall_f1,
        total_f1_count,
        overall_bleu,
        overall_judge * 100.0,
        total_judge_pass,
        total_judge_count,
    );

    println!(
        "\n  {:20} {:>10} {:>10} {:>15}",
        "Category", "Token-F1", "BLEU-1", "LLM Judge"
    );
    println!("  {}", "-".repeat(58));

    for cat in &CATEGORY_ORDER {
        let (f1_sum, f1_n) = f1_scores.get(*cat).copied().unwrap_or((0.0, 0));
        let (b_sum, b_n) = bleu_scores.get(*cat).copied().unwrap_or((0.0, 0));
        let (j_pass, j_total) = judge_scores.get(*cat).copied().unwrap_or((0, 0));

        let f1_avg = if f1_n > 0 { f1_sum / f1_n as f64 } else { 0.0 };
        let b_avg = if b_n > 0 { b_sum / b_n as f64 } else { 0.0 };
        let j_rate = if j_total > 0 {
            j_pass as f64 / j_total as f64
        } else {
            0.0
        };

        println!(
            "  {:20} {:>10.3} {:>10.3} {:>6}/{:<4} ({:.0}%)",
            cat, f1_avg, b_avg, j_pass, j_total, j_rate * 100.0
        );
    }

    // Print any unknown categories
    let mut extras: Vec<_> = f1_scores
        .keys()
        .filter(|k| !CATEGORY_ORDER.contains(&k.as_str()))
        .collect();
    extras.sort();
    for cat in extras {
        let (f1_sum, f1_n) = f1_scores.get(cat.as_str()).copied().unwrap_or((0.0, 0));
        let (b_sum, b_n) = bleu_scores.get(cat.as_str()).copied().unwrap_or((0.0, 0));
        let (j_pass, j_total) = judge_scores.get(cat.as_str()).copied().unwrap_or((0, 0));

        let f1_avg = if f1_n > 0 { f1_sum / f1_n as f64 } else { 0.0 };
        let b_avg = if b_n > 0 { b_sum / b_n as f64 } else { 0.0 };
        let j_rate = if j_total > 0 {
            j_pass as f64 / j_total as f64
        } else {
            0.0
        };

        println!(
            "  {:20} {:>10.3} {:>10.3} {:>6}/{:<4} ({:.0}%)",
            cat, f1_avg, b_avg, j_pass, j_total, j_rate * 100.0
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Run LOCOMO on a single conversation for quick iteration.
///
/// Run: cargo test --test locomo locomo_single -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn locomo_single() {
    let dataset_path = std::env::var("LOCOMO_DATASET_PATH")
        .unwrap_or_else(|_| "data/locomo.json".to_string());

    if !Path::new(&dataset_path).exists() {
        eprintln!("LOCOMO dataset not found at {}.", dataset_path);
        eprintln!("Download and convert:");
        eprintln!("  curl -L https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10_raw.json");
        eprintln!("  python3 data/convert_locomo.py data/locomo10_raw.json data/locomo.json");
        return;
    }

    let dataset = load_dataset(&dataset_path);
    let conv_index: usize = env_usize("LOCOMO_CONV_INDEX", 0);
    let conv = &dataset.conversations[conv_index];

    println!(
        "LOCOMO Single Benchmark: conv {} ({} sessions, {} msgs, {} qs)",
        conv.id, conv.num_sessions, conv.messages.len(), conv.questions.len()
    );

    let result = eval_conversation(conv).await;

    println!(
        "\n  Time: ingest {:.0}s, dream {:.0}s, query {:.0}s",
        result.ingest_ms as f64 / 1000.0,
        result.dream_ms as f64 / 1000.0,
        result.query_ms as f64 / 1000.0,
    );

    print_results_table(
        &format!(
            "LOCOMO SINGLE — Conv {} | Methodology: Token-F1 (official) + BLEU-1 + LLM-Judge",
            result.conv_id
        ),
        &result.category_f1,
        &result.category_bleu,
        &result.category_judge,
    );
}

/// Run LOCOMO on ALL conversations in the dataset.
///
/// WARNING: This takes many hours with a real LLM (10 conversations,
/// ~5900 messages to ingest, ~2000 questions to answer + judge).
///
/// Run: cargo test --test locomo locomo_full -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn locomo_full() {
    let dataset_path = std::env::var("LOCOMO_DATASET_PATH")
        .unwrap_or_else(|_| "data/locomo.json".to_string());

    if !Path::new(&dataset_path).exists() {
        eprintln!("LOCOMO dataset not found at {}.", dataset_path);
        eprintln!("Download and convert:");
        eprintln!("  curl -L https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10_raw.json");
        eprintln!("  python3 data/convert_locomo.py data/locomo10_raw.json data/locomo.json");
        return;
    }

    let dataset = load_dataset(&dataset_path);
    println!(
        "LOCOMO Full Benchmark: {} conversations, {} questions, {} messages",
        dataset.num_conversations, dataset.total_questions, dataset.total_messages
    );

    let concurrency: usize = env_usize("LOCOMO_CONCURRENCY", 2);
    println!("  Concurrency: {} conversations at a time", concurrency);

    let full_start = Instant::now();
    let mut grand_f1: HashMap<String, (f64, usize)> = HashMap::new();
    let mut grand_bleu: HashMap<String, (f64, usize)> = HashMap::new();
    let mut grand_judge: HashMap<String, (usize, usize)> = HashMap::new();
    let mut grand_questions = 0;

    // Run conversations in parallel batches
    for chunk in dataset.conversations.chunks(concurrency) {
        let mut set = tokio::task::JoinSet::new();

        for conv in chunk {
            let conv_owned = conv.clone();
            set.spawn(async move { eval_conversation(&conv_owned).await });
        }

        while let Some(join_result) = set.join_next().await {
            let result = join_result.expect("task panicked");
            grand_questions += result.questions_asked;

            for (cat, (sum, count)) in &result.category_f1 {
                let entry = grand_f1.entry(cat.clone()).or_insert((0.0, 0));
                entry.0 += sum;
                entry.1 += count;
            }
            for (cat, (sum, count)) in &result.category_bleu {
                let entry = grand_bleu.entry(cat.clone()).or_insert((0.0, 0));
                entry.0 += sum;
                entry.1 += count;
            }
            for (cat, (passed, total)) in &result.category_judge {
                let entry = grand_judge.entry(cat.clone()).or_insert((0, 0));
                entry.0 += passed;
                entry.1 += total;
            }

            // Running total
            let run_f1: f64 = grand_f1.values().map(|(s, _)| s).sum();
            let run_count: usize = grand_f1.values().map(|(_, c)| c).sum();
            let avg = if run_count > 0 {
                run_f1 / run_count as f64
            } else {
                0.0
            };
            println!(
                "\n  Running total: Token-F1={:.3} across {} questions",
                avg, run_count
            );
        }
    }

    let total_secs = full_start.elapsed().as_secs();

    let header = format!(
        "LOCOMO FULL RESULTS — {} convs, {} qs | {}m {}s\n  \
         Methodology: Token-F1 (official, Maharana et al. ACL 2024) + BLEU-1 + LLM-Judge",
        dataset.num_conversations,
        grand_questions,
        total_secs / 60,
        total_secs % 60
    );

    print_results_table(&header, &grand_f1, &grand_bleu, &grand_judge);
}

// ---------------------------------------------------------------------------
// Unit tests for scoring functions (always run, no LLM needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod scoring_tests {
    use super::*;

    #[test]
    fn test_token_f1_exact_match() {
        let (_, _, f1) = token_f1("7 May 2023", "7 May 2023");
        assert!((f1 - 1.0).abs() < 0.01, "Exact match should be F1=1.0, got {}", f1);
    }

    #[test]
    fn test_token_f1_partial_match() {
        let (p, r, f1) = token_f1("May 2023 event happened", "7 May 2023");
        assert!(f1 > 0.0 && f1 < 1.0, "Partial match F1 should be between 0 and 1, got {}", f1);
        assert!(p > 0.0);
        assert!(r > 0.0);
    }

    #[test]
    fn test_token_f1_no_match() {
        let (_, _, f1) = token_f1("completely unrelated answer", "7 May 2023");
        assert!(f1 < 0.5, "No match should have low F1, got {}", f1);
    }

    #[test]
    fn test_token_f1_empty() {
        let (_, _, f1) = token_f1("", "some answer");
        assert_eq!(f1, 0.0);
        let (_, _, f1) = token_f1("some answer", "");
        assert_eq!(f1, 0.0);
        let (_, _, f1) = token_f1("", "");
        assert_eq!(f1, 1.0);
    }

    #[test]
    fn test_bleu1_exact() {
        let b = bleu1("7 May 2023", "7 May 2023");
        assert!((b - 1.0).abs() < 0.01, "Exact match BLEU-1 should be ~1.0, got {}", b);
    }

    #[test]
    fn test_bleu1_no_match() {
        let b = bleu1("completely different words", "another set of tokens");
        assert!(b < 0.5, "No overlap BLEU-1 should be low, got {}", b);
    }

    #[test]
    fn test_tokenize_removes_stop_words() {
        let tokens = tokenize("the quick brown fox is a very fast animal");
        assert!(!tokens.contains(&"the".to_string()));
        assert!(!tokens.contains(&"is".to_string()));
        assert!(!tokens.contains(&"a".to_string()));
        assert!(tokens.contains(&"quick".to_string()));
        assert!(tokens.contains(&"brown".to_string()));
        assert!(tokens.contains(&"fox".to_string()));
    }

    #[test]
    fn test_parse_locomo_timestamp() {
        let ts = parse_locomo_timestamp("1:56 pm on 8 May, 2023");
        assert!(ts.is_some(), "Should parse LOCOMO timestamp");
        let dt = ts.unwrap();
        assert_eq!(dt.format("%Y-%m-%d").to_string(), "2023-05-08");
    }
}
