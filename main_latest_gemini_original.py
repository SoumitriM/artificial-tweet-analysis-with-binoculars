import json
from pathlib import Path
from binoculars import Binoculars
from tqdm import tqdm

# Initialize model
bino = Binoculars()

# =========================
# CONFIG
# =========================
INPUT_FILE = Path("/pc2/users/s/soumitri/binoculars/Binoculars/datasets/generated_tweets/gemini_2.5pro_train_generated.json")

OUTPUT_DIR = INPUT_FILE.parent / "binoculars_outputs"
PROGRESS_FILE = OUTPUT_DIR / "gemini_generated_binocular_progress.json"

GENERATED_OUTPUT_PATH = OUTPUT_DIR / "gemini_generated_binocular.jsonl"
ERROR_OUTPUT_PATH = OUTPUT_DIR / "gemini_generated_binocular_errors.jsonl"

BATCH_SIZE = 10
SAVE_EVERY = 10

# Set to None to process all items
MAX_ITEMS = None

# =========================
# SETUP
# =========================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_progress(progress_file: Path) -> dict:
    if progress_file.exists():
        with open(progress_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "input_file": str(INPUT_FILE),
        "last_processed_index": 0,
        "completed": False
    }


def save_progress(progress_file: Path, progress: dict) -> None:
    tmp_file = progress_file.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)
    tmp_file.replace(progress_file)


def get_last_written_id(output_path: Path) -> int | None:
    if not output_path.exists():
        return None

    last_line = None
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                last_line = line

    if not last_line:
        return None

    try:
        record = json.loads(last_line)
    except json.JSONDecodeError:
        return None

    last_id = record.get("id")
    return last_id if isinstance(last_id, int) else None


progress = load_progress(PROGRESS_FILE)

if progress.get("completed", False):
    print(f"Input file already completed: {INPUT_FILE}")
    raise SystemExit(0)

if not INPUT_FILE.exists():
    print(f"Input file not found: {INPUT_FILE}")
    raise SystemExit(1)

print(f"Processing file: {INPUT_FILE}")

with open(ERROR_OUTPUT_PATH, "a", encoding="utf-8") as err_f, \
     open(GENERATED_OUTPUT_PATH, "a", encoding="utf-8") as gen_f:

    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"{INPUT_FILE.name} does not contain a top-level list.")

        if MAX_ITEMS is not None:
            data = data[:MAX_ITEMS]

        total_items = len(data)
        start_index = progress.get("last_processed_index", 0)

        if start_index == 0:
            last_written_id = get_last_written_id(GENERATED_OUTPUT_PATH)
            if last_written_id is not None:
                for idx, item in enumerate(data):
                    if item.get("id") == last_written_id:
                        start_index = idx + 1
                        break

        if start_index >= total_items:
            progress["completed"] = True
            save_progress(PROGRESS_FILE, progress)
            print(f"Marked as completed: {INPUT_FILE.name}")
            raise SystemExit(0)

        processed_since_flush = 0

        with tqdm(
            total=total_items,
            initial=start_index,
            desc=INPUT_FILE.name,
            unit="tweet"
        ) as pbar:

            for i in range(start_index, total_items, BATCH_SIZE):
                batch = data[i:i + BATCH_SIZE]

                for j, item in enumerate(batch, start=i):
                    tweet_id = item.get("id")
                    generated_text = item.get("generated", "")

                    try:
                        generated_score = (
                            bino.compute_score(generated_text)
                            if generated_text else None
                        )

                        generated_record = {
                            "source_file": INPUT_FILE.name,
                            "id": tweet_id,
                            "generated": generated_text,
                            "binoculars_value": float(generated_score) if generated_score is not None else None
                        }

                        gen_f.write(json.dumps(generated_record, ensure_ascii=False) + "\n")

                    except Exception as e:
                        err_f.write(json.dumps({
                            "source_file": INPUT_FILE.name,
                            "id": tweet_id,
                            "error": str(e)
                        }, ensure_ascii=False) + "\n")

                    # Save progress as next index to process
                    progress["last_processed_index"] = j + 1
                    processed_since_flush += 1
                    pbar.update(1)

                    if processed_since_flush % SAVE_EVERY == 0:
                        gen_f.flush()
                        err_f.flush()
                        save_progress(PROGRESS_FILE, progress)

        # Final flush after file finishes
        gen_f.flush()
        err_f.flush()

        progress["completed"] = True
        save_progress(PROGRESS_FILE, progress)

        print(f"Completed file: {INPUT_FILE.name}")

    except Exception as e:
        err_f.write(json.dumps({
            "source_file": INPUT_FILE.name,
            "id": None,
            "error": f"FILE_LEVEL_ERROR: {str(e)}"
        }, ensure_ascii=False) + "\n")
        err_f.flush()
        save_progress(PROGRESS_FILE, progress)
        print(f"Error processing file {INPUT_FILE.name}: {e}")
