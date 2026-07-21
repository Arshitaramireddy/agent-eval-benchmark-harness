"""
multiwoz_loader.py

Loads real conversational data from MultiWOZ (a public, widely-used
multi-domain task-oriented dialogue dataset) via Hugging Face's
`datasets` library, and extracts realistic user utterances to use as
eval test questions for the agent.

WHY MULTIWOZ SPECIFICALLY:
MultiWOZ contains real (crowd-sourced) multi-turn conversations between
users and a simulated booking/support system across domains like hotels,
restaurants, taxis, and trains. Pulling real user phrasing from this
dataset — rather than writing our own test questions — is what actually
satisfies "experience working with conversational datasets," since the
questions have realistic phrasing variance we didn't design ourselves.

WHAT WE USE IT FOR:
We are NOT trying to replicate MultiWOZ's exact domains (hotel/taxi
booking systems) with our agent. We're using its user turns as a source
of realistic, varied phrasing for eval questions relevant to OUR domain
(flight bookings + policy questions) — e.g. "I'd like to cancel my
booking" is a realistic phrasing pattern regardless of whether the
original MultiWOZ conversation was about a hotel or a flight.

NOTE: this requires network access to Hugging Face's servers to download
the dataset (a few hundred MB, cached locally after first download).
Not reachable from Claude's sandbox — must run on your machine.
"""

from datasets import load_dataset

CACHE_DIR = "./hf_cache"


def load_multiwoz_sample(num_conversations: int = 20) -> list[dict]:
    """
    Download (or use cached) MultiWOZ data and return a sample of
    conversations, each as a dict with the dialogue id and its list of
    user turns (the system/agent turns are discarded — we only want
    realistic USER phrasing to inspire our own eval questions).
    """
    dataset = load_dataset("tuetschek/multi_woz_v22", cache_dir=CACHE_DIR)
    split = dataset["train"]

    conversations = []
    for i, example in enumerate(split):
        if i >= num_conversations:
            break
        # MultiWOZ's structure: each example has a "turns" field with
        # alternating speaker roles. speaker 0 = user, speaker 1 = system.
        user_turns = [
            text
            for speaker, text in zip(example["turns"]["speaker"], example["turns"]["utterance"])
            if speaker == 0
        ]
        conversations.append({"dialogue_id": example["dialogue_id"], "user_turns": user_turns})

    return conversations


def extract_sample_user_questions(num_conversations: int = 20, questions_per_convo: int = 2) -> list[str]:
    """
    Pull a flat list of real user utterances out of a MultiWOZ sample —
    useful as raw material for writing eval test questions with
    realistic phrasing variance, rather than questions we invented
    ourselves (which would all sound similar to each other).
    """
    conversations = load_multiwoz_sample(num_conversations)
    questions = []
    for convo in conversations:
        questions.extend(convo["user_turns"][:questions_per_convo])
    return questions


if __name__ == "__main__":
    # Manual smoke test — run this file directly on a machine with real
    # internet access. First run downloads the dataset (can take a
    # couple minutes); subsequent runs use the local cache and are fast.
    print("Downloading/loading MultiWOZ sample (first run may take a minute)...")
    questions = extract_sample_user_questions(num_conversations=5, questions_per_convo=2)
    print(f"\nPulled {len(questions)} real user utterances from MultiWOZ:\n")
    for q in questions:
        print(f"  - {q}")