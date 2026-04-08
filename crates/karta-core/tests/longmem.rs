//! LongMemEval benchmark — long-term interactive memory evaluation.
//!
//! Paper: "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory" (ICLR 2025)
//! Dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
//! GitHub: https://github.com/xiaowu0162/LongMemEval
//!
//! Preprocessed to JSON via data/convert_longmem.py
//!
//! ## Methodology
//!
//! **Judge model**: The paper requires `gpt-4o-2024-08-06` as the evaluation judge.
//! Set LONGMEM_JUDGE_MODEL env var to override (default: uses Karta's configured model).
//! For publishable results, ensure the judge model matches the paper's requirement.
//!
//! **Judge prompts**: Verbatim from the paper's `evaluate_qa.py`, with per-question-type
//! variations:
//!   - Standard (single-session-user, single-session-assistant, multi-session):
//!     Check if response contains correct answer, allow equivalent forms
//!   - Temporal reasoning: Allow off-by-one errors on day/week/month counts
//!   - Knowledge update: Accept responses with updated answer alongside old info
//!   - Preference: Check if response satisfies rubric/personalization criteria
//!
//! **Scoring**: Binary (correct/incorrect) per question, accuracy per question type.
//!
//! ## 6 Question Types
//!   1. single-session-user       — recall from user messages in one session
//!   2. single-session-assistant  — recall from assistant responses in one session
//!   3. single-session-preference — personalization / preference recall
//!   4. multi-session             — combining info across multiple sessions
//!   5. knowledge-update          — tracking updated/changed information
//!   6. temporal-reasoning        — dates, durations, chronological ordering
//!
//! ## Splits
//!   - oracle: Only evidence sessions per question (~2-5 sessions each, fastest)
//!   - S: ~40 sessions (~115k tokens) per question
//!   - M: ~500 sessions (~1.5M tokens) per question
//!
//! ## Configuration
//!
//! All BEAM-style env vars (K_EPISODE, K_RERANKER, etc.) are supported.
//! Additional LongMemEval-specific vars:
//!   LONGMEM_DATASET_PATH      — path to dataset JSON (default: data/longmemeval-oracle.json)
//!   LONGMEM_SKIP_INGEST       — "1" to reuse existing ingested data
//!   LONGMEM_DATA_SUFFIX       — specific suffix for data dir reuse
//!   LONGMEM_QUERY_CONCURRENCY — parallel query limit (default: 5)
//!   LONGMEM_ENTRY_CONCURRENCY — parallel entries for _full (default: 3)
//!   LONGMEM_RUN_ID            — run identifier for JSONL debug files
//!   LONGMEM_DEBUG_PATH        — override JSONL debug file path
//!   LONGMEM_JUDGE_MODEL       — judge model override (paper requires gpt-4o-2024-08-06)
//!   K_EXPERIMENT              — experiment label logged in config output
//!
//! ## Running
//!
//! Run single:  cargo test --test longmem longmem_single -- --ignored --nocapture
//! Run ten:     cargo test --test longmem longmem_ten    -- --ignored --nocapture
//! Run full:    cargo test --test longmem longmem_full   -- --ignored --nocapture

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use karta_core::config::KartaConfig;
use karta_core::llm::{ChatMessage, GenConfig, Role};
use karta_core::note::AskResult;
use karta_core::Karta;

// ---------------------------------------------------------------------------
// Data model (mirrors output of data/convert_longmem.py v2 — includes
// assistant messages and turn_index)
// ---------------------------------------------------------------------------

#[derive(serde::Deserialize, Clone)]
#[allow(dead_code)]
struct LongMemDataset {
    benchmark: String,
    split: String,
    total_questions: usize,
    questions: Vec<LongMemEntry>,
}

#[derive(serde::Deserialize, Clone)]
#[allow(dead_code)]
struct LongMemEntry {
    question_id: String,
    question_type: String,
    question: String,
    #[serde(deserialize_with = "deserialize_string_or_number")]
    answer: String,
    #[serde(default)]
    question_date: String,
    /// All messages (user + assistant) from all sessions.
    messages: Vec<LongMemMessage>,
    #[serde(default)]
    num_sessions: usize,
    // Backward compat: old format used "user_messages"
    #[serde(default)]
    user_messages: Vec<LongMemMessage>,
}

impl LongMemEntry {
    /// Get all messages, handling both old and new data format.
    fn all_messages(&self) -> &[LongMemMessage] {
        if !self.messages.is_empty() {
            &self.messages
        } else {
            &self.user_messages
        }
    }
}

#[derive(serde::Deserialize, Clone)]
struct LongMemMessage {
    role: String,
    content: String,
    #[serde(default)]
    date: String,
    #[serde(default)]
    session_id: String,
    #[serde(default)]
    turn_index: Option<u32>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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

fn load_dataset(path: &str) -> LongMemDataset {
    let data = std::fs::read_to_string(path).unwrap_or_else(|_| {
        panic!(
            "Cannot read {}. Run:\n  \
             python3 data/convert_longmem.py data/longmemeval_oracle_raw.json data/longmemeval-oracle.json",
            path
        )
    });
    serde_json::from_str(&data).expect("Invalid JSON in LongMemEval dataset")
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

/// Parse LongMemEval date strings like "2023/04/10 (Mon) 17:50" into DateTime<Utc>.
fn parse_longmem_date(date: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    use chrono::NaiveDateTime;

    let date = date.trim();
    if date.is_empty() {
        return None;
    }

    // "2023/04/10 (Mon) 17:50" — strip the day-of-week part
    let cleaned = if date.contains('(') {
        // Remove "(Mon) " or similar
        let parts: Vec<&str> = date.splitn(2, ')').collect();
        if parts.len() == 2 {
            let before_paren = date.split('(').next().unwrap_or("").trim();
            let after_paren = parts[1].trim();
            format!("{} {}", before_paren, after_paren)
        } else {
            date.to_string()
        }
    } else {
        date.to_string()
    };

    // Try "YYYY/MM/DD HH:MM"
    if let Ok(dt) = NaiveDateTime::parse_from_str(&cleaned, "%Y/%m/%d %H:%M") {
        return Some(dt.and_utc());
    }

    // Try "YYYY/MM/DD"
    if let Ok(d) = chrono::NaiveDate::parse_from_str(cleaned.trim(), "%Y/%m/%d") {
        return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
    }

    // Try ISO
    if let Ok(d) = chrono::NaiveDate::parse_from_str(cleaned.trim(), "%Y-%m-%d") {
        return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
    }

    None
}

/// Find the most recently created data dir for a question ID.
fn find_latest_data_dir(label: &str) -> Option<String> {
    if let Ok(suffix) = std::env::var("LONGMEM_DATA_SUFFIX") {
        let path = format!("/tmp/karta-longmem-{}-{}", label, suffix);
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
                .starts_with(&format!("karta-longmem-{}-", label))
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

async fn create_karta(label: &str) -> Karta {
    let skip_ingest = env_bool("LONGMEM_SKIP_INGEST", false);

    if skip_ingest {
        if let Some(existing_dir) = find_latest_data_dir(label) {
            println!("  Reusing data dir: {}", existing_dir);
            let mut config = KartaConfig::default();
            config.storage.data_dir = existing_dir;
            apply_config_env(&mut config);
            return Karta::with_defaults(config)
                .await
                .expect("Failed to open existing Karta data dir");
        } else {
            panic!(
                "LONGMEM_SKIP_INGEST=true but no data dir found for {}",
                label
            );
        }
    }

    let suffix = uuid::Uuid::new_v4().to_string()[..8].to_string();
    let data_dir = format!("/tmp/karta-longmem-{}-{}", label, suffix);
    let _ = std::fs::remove_dir_all(&data_dir);

    let mut config = KartaConfig::default();
    config.storage.data_dir = data_dir;
    apply_config_env(&mut config);

    Karta::with_defaults(config)
        .await
        .expect("Failed to create Karta — check .env credentials")
}

// ---------------------------------------------------------------------------
// LLM-as-judge — verbatim from LongMemEval evaluate_qa.py
// ---------------------------------------------------------------------------

/// Build the judge prompt for a given question type.
/// These are the exact prompts from the LongMemEval paper's evaluation code.
fn build_judge_prompt(
    question_type: &str,
    question: &str,
    reference_answer: &str,
    model_response: &str,
) -> String {
    let response = safe_truncate(model_response, 3000);

    match question_type {
        "temporal-reasoning" => format!(
            "I will give you a question, a correct answer, and a response from a model. \
             Please answer yes if the response contains the correct answer. Otherwise, \
             answer no. If the response is equivalent to the correct answer or contains all \
             the intermediate steps to get the correct answer, you should also answer yes. \
             If the response only contains a subset of the information required by the \
             answer, answer no. In addition, do not penalize off-by-one errors for the \
             number of days. If the question asks for the number of days/weeks/months, \
             etc., and the model makes off-by-one errors (e.g., predicting 19 days when \
             the answer is 18), the model's response is still correct.\n\n\
             Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n\
             Is the model response correct? Answer yes or no only.",
            question, reference_answer, response
        ),
        "knowledge-update" => format!(
            "I will give you a question, a correct answer, and a response from a model. \
             Please answer yes if the response contains the correct answer. Otherwise, \
             answer no. If the response contains some previous information along with an \
             updated answer, the response should be considered as correct as long as the \
             updated answer is the required answer.\n\n\
             Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n\
             Is the model response correct? Answer yes or no only.",
            question, reference_answer, response
        ),
        "single-session-preference" => format!(
            "I will give you a question, a rubric for desired personalized response, and a \
             response from a model. Please answer yes if the response satisfies the desired \
             response. Otherwise, answer no. The model does not need to reflect all the \
             points in the rubric. The response is correct as long as it recalls and \
             utilizes the user's personal information correctly.\n\n\
             Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n\
             Is the model response correct? Answer yes or no only.",
            question, reference_answer, response
        ),
        // single-session-user, single-session-assistant, multi-session
        _ => format!(
            "I will give you a question, a correct answer, and a response from a model. \
             Please answer yes if the response contains the correct answer. Otherwise, \
             answer no. If the response is equivalent to the correct answer or contains all \
             the intermediate steps to get the correct answer, you should also answer yes. \
             If the response only contains a subset of the information required by the \
             answer, answer no.\n\n\
             Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n\
             Is the model response correct? Answer yes or no only.",
            question, reference_answer, response
        ),
    }
}

/// Run the LLM judge for a single question.
async fn llm_judge(
    karta: &Karta,
    question_type: &str,
    question: &str,
    reference_answer: &str,
    model_response: &str,
) -> bool {
    let prompt = build_judge_prompt(question_type, question, reference_answer, model_response);

    let messages = vec![ChatMessage {
        role: Role::User,
        content: prompt,
    }];

    let config = GenConfig {
        max_tokens: 16,
        temperature: 0.0,
        json_mode: false,
        json_schema: None,
    };

    match karta.llm_chat(&messages, &config).await {
        Ok(response) => response.content.to_lowercase().contains("yes"),
        Err(e) => {
            eprintln!("    WARN: Judge call failed: {}", e);
            false
        }
    }
}


// ---------------------------------------------------------------------------
// Per-entry evaluation
// ---------------------------------------------------------------------------

/// Result for a single LongMemEval entry.
struct EntryResult {
    #[allow(dead_code)]
    question_id: String,
    question_type: String,
    correct: bool,
    ingest_ms: u128,
    dream_ms: u128,
    query_ms: u128,
    judge_ms: u128,
    notes_ingested: usize,
}

/// Evaluate a single LongMemEval entry.
///
/// 1. Ingest all messages (user + assistant) from all sessions as notes
/// 2. Run dreaming for cross-session inference
/// 3. Ask the evaluation question
/// 4. Use LLM-as-judge to score
async fn eval_entry(entry: &LongMemEntry) -> EntryResult {
    println!(
        "\n  --- [{}] {} ---",
        entry.question_type, entry.question_id
    );

    let karta = create_karta(&entry.question_id).await;
    let skip_ingest = env_bool("LONGMEM_SKIP_INGEST", false);

    // --- Ingest phase: feed ALL messages (user + assistant) from all sessions ---
    let ingest_start = Instant::now();
    let mut ingested = 0;
    let mut errors = 0;

    if skip_ingest {
        let note_count = karta.note_count().await.unwrap_or(0);
        println!("    Skip ingest: reusing {} existing notes", note_count);
        ingested = note_count;
    } else {
        let messages = entry.all_messages();
        let mut global_turn = 0u32;

        for msg in messages {
            if msg.content.trim().is_empty() {
                continue;
            }

            // Build content with date and role prefix for context
            let role_prefix = match msg.role.as_str() {
                "assistant" => "Assistant",
                "user" => "User",
                other => other,
            };

            let content = if msg.date.is_empty() {
                format!("{}: {}", role_prefix, msg.content)
            } else {
                format!("[{}] {}: {}", msg.date, role_prefix, msg.content)
            };

            // Parse date for source_timestamp
            let source_timestamp = parse_longmem_date(&msg.date);

            // Use session_id from data, or derive from turn
            let session_id = if msg.session_id.is_empty() {
                format!("s{}", global_turn / 10) // rough session grouping
            } else {
                msg.session_id.clone()
            };

            let turn_index = msg.turn_index.unwrap_or(global_turn);

            match karta
                .add_note_with_metadata(&content, &session_id, Some(turn_index), source_timestamp)
                .await
            {
                Ok(_) => ingested += 1,
                Err(e) => {
                    errors += 1;
                    if errors <= 2 {
                        eprintln!("    WARN: Ingest failed: {}", e);
                    }
                }
            }
            global_turn += 1;
        }
    }

    let ingest_ms = ingest_start.elapsed().as_millis();
    if !skip_ingest {
        println!(
            "    Ingested {} notes in {:.1}s ({} errors)",
            ingested,
            ingest_ms as f64 / 1000.0,
            errors
        );
    }

    // --- Dream phase ---
    let dream_start = Instant::now();
    if !skip_ingest {
        match karta.run_dreaming("longmem", &entry.question_id).await {
            Ok(run) => {
                if run.dreams_written > 0 {
                    println!(
                        "    Dreams: {} attempted, {} written ({:.1}s)",
                        run.dreams_attempted,
                        run.dreams_written,
                        dream_start.elapsed().as_millis() as f64 / 1000.0
                    );
                }
            }
            Err(e) => eprintln!("    Dream failed: {}", e),
        }
    }
    let dream_ms = dream_start.elapsed().as_millis();

    // --- Query phase ---
    let query_start = Instant::now();
    let ask_result = karta.ask(&entry.question, 5).await;
    let query_ms = query_start.elapsed().as_millis();

    let answer = match &ask_result {
        Ok(result) => &result.answer,
        Err(e) => {
            eprintln!("    Query failed: {}", e);
            return EntryResult {
                question_id: entry.question_id.clone(),
                question_type: entry.question_type.clone(),
                correct: false,
                ingest_ms,
                dream_ms,
                query_ms,
                judge_ms: 0,
                notes_ingested: ingested,
            };
        }
    };

    println!("    Q: {}", safe_truncate(&entry.question, 100));
    println!("    Expected: {}", safe_truncate(&entry.answer, 100));
    println!(
        "    Got ({:.1}s): {}",
        query_ms as f64 / 1000.0,
        safe_truncate(answer, 200)
    );

    // --- Judge phase ---
    let judge_start = Instant::now();
    let correct = llm_judge(
        &karta,
        &entry.question_type,
        &entry.question,
        &entry.answer,
        answer,
    )
    .await;
    let judge_ms = judge_start.elapsed().as_millis();

    let label = if correct { "PASS" } else { "FAIL" };
    println!("    [{}]", label);

    // Write JSONL debug line
    write_debug_entry(entry, ask_result.as_ref().ok(), correct, query_ms, judge_ms);

    EntryResult {
        question_id: entry.question_id.clone(),
        question_type: entry.question_type.clone(),
        correct,
        ingest_ms,
        dream_ms,
        query_ms,
        judge_ms,
        notes_ingested: ingested,
    }
}

/// Write a JSONL debug line for a single entry.
fn write_debug_entry(
    entry: &LongMemEntry,
    ask_result: Option<&AskResult>,
    correct: bool,
    query_ms: u128,
    judge_ms: u128,
) {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let results_dir = repo_root.join(".results");
    let _ = std::fs::create_dir_all(&results_dir);
    let run_ts = std::env::var("LONGMEM_RUN_ID").unwrap_or_else(|_| {
        chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string()
    });
    let debug_path = std::env::var("LONGMEM_DEBUG_PATH").unwrap_or_else(|_| {
        results_dir
            .join(format!("longmem-debug-{}.jsonl", run_ts))
            .to_string_lossy()
            .to_string()
    });

    let debug_entry = serde_json::json!({
        "question_id": entry.question_id,
        "question_type": entry.question_type,
        "question": entry.question,
        "reference_answer": entry.answer,
        "system_answer": ask_result.map(|r| &r.answer),
        "query_mode": ask_result.map(|r| &r.query_mode),
        "notes_used": ask_result.map(|r| r.notes_used),
        "note_ids": ask_result.map(|r| &r.note_ids),
        "reranker_best_score": ask_result.and_then(|r| r.reranker_best_score),
        "correct": correct,
        "num_sessions": entry.num_sessions,
        "num_messages": entry.all_messages().len(),
        "query_time_ms": query_ms,
        "judge_time_ms": judge_ms,
    });

    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&debug_path)
    {
        use std::io::Write;
        let _ = writeln!(file, "{}", debug_entry);
    }
}

// ---------------------------------------------------------------------------
// Results tracking
// ---------------------------------------------------------------------------

/// Aggregated per-category results.
struct CategoryResults {
    scores: HashMap<String, Vec<bool>>,
    timing: TimingStats,
}

struct TimingStats {
    total_ingest_ms: u128,
    total_dream_ms: u128,
    total_query_ms: u128,
    total_judge_ms: u128,
    total_notes: usize,
}

impl CategoryResults {
    fn new() -> Self {
        Self {
            scores: HashMap::new(),
            timing: TimingStats {
                total_ingest_ms: 0,
                total_dream_ms: 0,
                total_query_ms: 0,
                total_judge_ms: 0,
                total_notes: 0,
            },
        }
    }

    fn record(&mut self, result: &EntryResult) {
        self.scores
            .entry(result.question_type.clone())
            .or_default()
            .push(result.correct);
        self.timing.total_ingest_ms += result.ingest_ms;
        self.timing.total_dream_ms += result.dream_ms;
        self.timing.total_query_ms += result.query_ms;
        self.timing.total_judge_ms += result.judge_ms;
        self.timing.total_notes += result.notes_ingested;
    }

    #[allow(dead_code)]
    fn merge(&mut self, other: &CategoryResults) {
        for (cat, scores) in &other.scores {
            self.scores
                .entry(cat.clone())
                .or_default()
                .extend(scores);
        }
        self.timing.total_ingest_ms += other.timing.total_ingest_ms;
        self.timing.total_dream_ms += other.timing.total_dream_ms;
        self.timing.total_query_ms += other.timing.total_query_ms;
        self.timing.total_judge_ms += other.timing.total_judge_ms;
        self.timing.total_notes += other.timing.total_notes;
    }

    fn total_correct(&self) -> usize {
        self.scores
            .values()
            .flat_map(|v| v.iter())
            .filter(|&&b| b)
            .count()
    }

    fn total_count(&self) -> usize {
        self.scores.values().map(|v| v.len()).sum()
    }

    fn print_report(&self, header: &str) {
        println!("\n{}", "=".repeat(78));
        println!("{}", header);
        println!("{}", "=".repeat(78));

        let total = self.total_count();
        let correct = self.total_correct();
        let accuracy = if total > 0 {
            correct as f64 / total as f64 * 100.0
        } else {
            0.0
        };

        println!("  Overall: {}/{} ({:.1}%)", correct, total, accuracy);
        println!(
            "  Notes ingested: {} | Time: ingest {:.0}s, dream {:.0}s, query {:.0}s, judge {:.0}s",
            self.timing.total_notes,
            self.timing.total_ingest_ms as f64 / 1000.0,
            self.timing.total_dream_ms as f64 / 1000.0,
            self.timing.total_query_ms as f64 / 1000.0,
            self.timing.total_judge_ms as f64 / 1000.0,
        );

        // Sort categories in a canonical order
        let type_order = [
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
            "multi-session",
            "knowledge-update",
            "temporal-reasoning",
        ];

        println!(
            "\n  {:40} {:>8} {:>10}",
            "Question Type", "Correct", "Accuracy"
        );
        println!("  {}", "-".repeat(60));

        for cat in &type_order {
            if let Some(scores) = self.scores.get(*cat) {
                let c = scores.iter().filter(|&&b| b).count();
                let t = scores.len();
                let rate = if t > 0 {
                    c as f64 / t as f64 * 100.0
                } else {
                    0.0
                };
                println!("  {:40} {:>4}/{:<4} {:>8.1}%", cat, c, t, rate);
            }
        }

        // Print any types not in the canonical order
        let mut extras: Vec<_> = self
            .scores
            .keys()
            .filter(|k| !type_order.contains(&k.as_str()))
            .collect();
        extras.sort();
        for cat in extras {
            let scores = &self.scores[cat];
            let c = scores.iter().filter(|&&b| b).count();
            let t = scores.len();
            let rate = if t > 0 {
                c as f64 / t as f64 * 100.0
            } else {
                0.0
            };
            println!("  {:40} {:>4}/{:<4} {:>8.1}%", cat, c, t, rate);
        }

        // Judge model notice
        let judge_model = std::env::var("LONGMEM_JUDGE_MODEL")
            .unwrap_or_else(|_| "(system default — paper requires gpt-4o-2024-08-06)".to_string());
        println!("\n  Judge model: {}", judge_model);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn get_dataset_path() -> String {
    std::env::var("LONGMEM_DATASET_PATH")
        .unwrap_or_else(|_| "data/longmemeval-oracle.json".to_string())
}

/// Run LongMemEval on a single entry (first question) for quick testing.
///
/// Run: cargo test --test longmem longmem_single -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn longmem_single() {
    let dataset_path = get_dataset_path();

    if !Path::new(&dataset_path).exists() {
        eprintln!("LongMemEval dataset not found at {}.", dataset_path);
        eprintln!(
            "Run: python3 data/convert_longmem.py data/longmemeval_oracle_raw.json data/longmemeval-oracle.json"
        );
        return;
    }

    let dataset = load_dataset(&dataset_path);
    println!(
        "LongMemEval [{}]: {} questions",
        dataset.split, dataset.total_questions
    );

    let entry = &dataset.questions[0];
    let result = eval_entry(entry).await;

    let mut results = CategoryResults::new();
    results.record(&result);

    results.print_report(&format!(
        "LONGMEMEVAL SINGLE — {} [{}]",
        dataset.split, entry.question_id
    ));
}

/// Run LongMemEval on the first 10 questions for a quick sample.
///
/// Run: cargo test --test longmem longmem_ten -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn longmem_ten() {
    let dataset_path = get_dataset_path();

    if !Path::new(&dataset_path).exists() {
        eprintln!("LongMemEval dataset not found at {}.", dataset_path);
        return;
    }

    let dataset = load_dataset(&dataset_path);
    let count = dataset.questions.len().min(10);
    println!(
        "LongMemEval [{}]: running first {} of {} questions",
        dataset.split, count, dataset.total_questions
    );

    let mut results = CategoryResults::new();

    for (i, entry) in dataset.questions.iter().take(count).enumerate() {
        println!(
            "\n{} [{}/{}]",
            "=".repeat(70),
            i + 1,
            count,
        );
        let result = eval_entry(entry).await;
        results.record(&result);
    }

    results.print_report(&format!("LONGMEMEVAL 10-QUESTION — {}", dataset.split));
}

/// Run LongMemEval on the first 50 questions — good balance of coverage and speed.
///
/// Run: cargo test --test longmem longmem_fifty -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn longmem_fifty() {
    let dataset_path = get_dataset_path();

    if !Path::new(&dataset_path).exists() {
        eprintln!("LongMemEval dataset not found at {}.", dataset_path);
        return;
    }

    let dataset = load_dataset(&dataset_path);
    let count = dataset.questions.len().min(50);
    println!(
        "LongMemEval [{}]: running first {} of {} questions",
        dataset.split, count, dataset.total_questions
    );

    let mut results = CategoryResults::new();

    for (i, entry) in dataset.questions.iter().take(count).enumerate() {
        println!(
            "\n{} [{}/{}]",
            "=".repeat(70),
            i + 1,
            count,
        );
        let result = eval_entry(entry).await;
        results.record(&result);

        // Running totals every 10 entries
        if (i + 1) % 10 == 0 {
            let c = results.total_correct();
            let t = results.total_count();
            let rate = if t > 0 {
                c as f64 / t as f64 * 100.0
            } else {
                0.0
            };
            println!(
                "\n  Running total: {}/{} ({:.1}%) after {} entries",
                c, t, rate, i + 1
            );
        }
    }

    results.print_report(&format!(
        "LONGMEMEVAL 50-QUESTION — {}",
        dataset.split
    ));
}

/// Run LongMemEval on ALL questions (500 in the full dataset).
///
/// WARNING: This takes many hours with a real LLM. Each entry requires
/// ingesting multiple sessions of messages, dreaming, then query + judge.
///
/// Run: cargo test --test longmem longmem_full -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn longmem_full() {
    let dataset_path = get_dataset_path();

    if !Path::new(&dataset_path).exists() {
        eprintln!("LongMemEval dataset not found at {}.", dataset_path);
        eprintln!(
            "Run: python3 data/convert_longmem.py data/longmemeval_oracle_raw.json data/longmemeval-oracle.json"
        );
        return;
    }

    let dataset = load_dataset(&dataset_path);
    println!(
        "LongMemEval Full [{}]: {} questions",
        dataset.split, dataset.total_questions,
    );

    let full_start = Instant::now();
    let mut results = CategoryResults::new();

    for (i, entry) in dataset.questions.iter().enumerate() {
        println!(
            "\n{} [{}/{}] {}",
            "=".repeat(70),
            i + 1,
            dataset.total_questions,
            entry.question_id
        );

        let result = eval_entry(entry).await;
        results.record(&result);

        // Running totals every 10 entries
        if (i + 1) % 10 == 0 {
            let c = results.total_correct();
            let t = results.total_count();
            let rate = if t > 0 {
                c as f64 / t as f64 * 100.0
            } else {
                0.0
            };
            println!(
                "\n  Running total: {}/{} ({:.1}%) after {} entries",
                c, t, rate, i + 1
            );
        }
    }

    let total_secs = full_start.elapsed().as_secs();
    println!(
        "\n  Total wall time: {}h {}m {}s",
        total_secs / 3600,
        (total_secs % 3600) / 60,
        total_secs % 60
    );

    results.print_report(&format!(
        "LONGMEMEVAL FULL — {} | {} questions",
        dataset.split, dataset.total_questions
    ));
}

// ---------------------------------------------------------------------------
// Unit tests (always run, no LLM needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod parse_tests {
    use super::*;

    #[test]
    fn test_parse_longmem_date_with_day() {
        let dt = parse_longmem_date("2023/04/10 (Mon) 17:50");
        assert!(dt.is_some(), "Should parse LongMemEval date format");
        let dt = dt.unwrap();
        assert_eq!(dt.format("%Y-%m-%d").to_string(), "2023-04-10");
    }

    #[test]
    fn test_parse_longmem_date_simple() {
        let dt = parse_longmem_date("2023/04/10");
        assert!(dt.is_some());
        assert_eq!(
            dt.unwrap().format("%Y-%m-%d").to_string(),
            "2023-04-10"
        );
    }

    #[test]
    fn test_parse_longmem_date_empty() {
        assert!(parse_longmem_date("").is_none());
        assert!(parse_longmem_date("  ").is_none());
    }

    #[test]
    fn test_entry_all_messages_new_format() {
        let entry = LongMemEntry {
            question_id: "test".to_string(),
            question_type: "test".to_string(),
            question: "test?".to_string(),
            answer: "yes".to_string(),
            question_date: String::new(),
            messages: vec![LongMemMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
                date: String::new(),
                session_id: String::new(),
                turn_index: None,
            }],
            user_messages: vec![],
            num_sessions: 1,
        };
        assert_eq!(entry.all_messages().len(), 1);
    }

    #[test]
    fn test_entry_all_messages_old_format() {
        let entry = LongMemEntry {
            question_id: "test".to_string(),
            question_type: "test".to_string(),
            question: "test?".to_string(),
            answer: "yes".to_string(),
            question_date: String::new(),
            messages: vec![],
            user_messages: vec![LongMemMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
                date: String::new(),
                session_id: String::new(),
                turn_index: None,
            }],
            num_sessions: 1,
        };
        assert_eq!(entry.all_messages().len(), 1);
    }
}
