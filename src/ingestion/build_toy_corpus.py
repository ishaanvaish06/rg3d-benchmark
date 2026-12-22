import json
from pathlib import Path


def build_corpus(output_dir: str | Path = "data/processed/toy_corpus") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    d1_t0 = {
        "doc_id": "d1",
        "title": "Project Orion Charter",
        "text": "Project Orion is led by Dr. Rao at the Bangalore Research Center. Project Orion focuses on low-latency retrieval systems and receives annual funding from Meridian Labs.",
    }
    d2_t0 = {
        "doc_id": "d2",
        "title": "Data Retention Policy",
        "text": "The standard data retention limit for telemetry logs is 30 days. Logs exceeding the retention limit are archived to cold storage by the compliance team.",
    }
    d3_t0 = {
        "doc_id": "d3",
        "title": "Meridian Labs Overview",
        "text": "Meridian Labs is headquartered in Hyderabad and sponsors three research initiatives, including Project Orion. Its chief scientist is Dr. Nair.",
    }
    d4_t0 = {
        "doc_id": "d4",
        "title": "Project Orion Hardware Allocation",
        "text": "Project Orion and Dr. Rao were allocated Cluster Alpha with 16 A100 GPUs for Q1 benchmarking. Cluster Alpha is maintained by the infrastructure group.",
    }
    d5_t0 = {
        "doc_id": "d5",
        "title": "Evaluation Protocol",
        "text": "All retrieval benchmarks must report exact match, F1 score, and end-to-end query latency in milliseconds across three random seeds.",
    }

    t0_docs = [d1_t0, d2_t0, d3_t0, d4_t0, d5_t0]

    d2_t1 = {
        "doc_id": "d2",
        "title": "Data Retention Policy",
        "text": "The standard data retention limit for telemetry logs is 90 days. Logs exceeding the retention limit are archived to cold storage by the compliance team.",
    }
    d6_t1 = {
        "doc_id": "d6",
        "title": "Security Audit Schedule",
        "text": "Meridian Labs conducts mandatory security audits every quarter. Dr. Nair oversees audit sign-off for all sponsored projects.",
    }

    t1_docs = [d1_t0, d2_t1, d3_t0, d5_t0, d6_t1]

    d1_t2 = {
        "doc_id": "d1",
        "title": "Orion Initiative Charter",
        "text": "Orion Initiative (formerly known as Project Orion) is led by Dr. Rao at the Bangalore Research Center. Orion Initiative focuses on low-latency retrieval systems and receives annual funding from Meridian Labs.",
    }

    t2_docs = [d1_t2, d2_t1, d3_t0, d5_t0, d6_t1]

    events = [
        {"transition": "t0->t1", "op": "ADD", "doc_id": "d6"},
        {"transition": "t0->t1", "op": "MODIFY", "doc_id": "d2"},
        {"transition": "t0->t1", "op": "DELETE", "doc_id": "d4"},
        {"transition": "t1->t2", "op": "MODIFY", "doc_id": "d1"},
    ]

    questions = [
        {
            "q_id": "q1",
            "q_type": "single_fact",
            "snapshot": "t0",
            "question": "Who leads Project Orion?",
            "gold_answer": "Dr. Rao",
            "stale_answer": None,
        },
        {
            "q_id": "q2",
            "q_type": "multi_hop",
            "snapshot": "t0",
            "question": "Who is the chief scientist of the organization that funds Project Orion?",
            "gold_answer": "Dr. Nair",
            "stale_answer": None,
        },
        {
            "q_id": "q3",
            "q_type": "updated_fact",
            "snapshot": "t1",
            "question": "What is the standard data retention limit for telemetry logs?",
            "gold_answer": "90 days",
            "stale_answer": "30 days",
        },
        {
            "q_id": "q4",
            "q_type": "single_fact",
            "snapshot": "t1",
            "question": "How often does Meridian Labs conduct mandatory security audits?",
            "gold_answer": "Every quarter",
            "stale_answer": None,
        },
        {
            "q_id": "q5",
            "q_type": "updated_fact",
            "snapshot": "t1",
            "question": "Which GPU cluster is currently allocated to Project Orion?",
            "gold_answer": "None (allocation document removed)",
            "stale_answer": "Cluster Alpha with 16 A100 GPUs",
        },
        {
            "q_id": "q6",
            "q_type": "multi_hop",
            "snapshot": "t2",
            "question": "Where is the organization that funds Orion Initiative headquartered?",
            "gold_answer": "Hyderabad",
            "stale_answer": None,
        },
        {
            "q_id": "q7",
            "q_type": "updated_fact",
            "snapshot": "t2",
            "question": "What is the current name of Project Orion?",
            "gold_answer": "Orion Initiative",
            "stale_answer": "Project Orion",
        },
        {
            "q_id": "q8",
            "q_type": "global_summary",
            "snapshot": "t2",
            "question": "Summarize the key policies and research initiatives associated with Meridian Labs.",
            "gold_answer": "Meridian Labs in Hyderabad (chief scientist Dr. Nair) funds Orion Initiative led by Dr. Rao in Bangalore, enforces a 90-day telemetry retention limit, and conducts quarterly security audits.",
            "stale_answer": None,
        },
    ]

    (out / "t0.json").write_text(json.dumps(t0_docs, indent=2), encoding="utf-8")
    (out / "t1.json").write_text(json.dumps(t1_docs, indent=2), encoding="utf-8")
    (out / "t2.json").write_text(json.dumps(t2_docs, indent=2), encoding="utf-8")
    (out / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    (out / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")


if __name__ == "__main__":
    build_corpus()
