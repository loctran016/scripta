import json

from src.llm.exam_gpt import config, pipeline
from src.llm.exam_gpt.preprocess import QuestionItem


def _state(tmp_path, questions, group=4):
    payload = {"questions": [{"id": q.id, "stem": q.stem, "options": q.options} for q in questions]}
    line = {"custom_id": f"exam__g{group}__short__0",
            "body": {"input": [{"role": "developer", "content": [{"type": "input_text", "text": "sys"}]},
                               {"role": "user", "content": [{"type": "input_text",
                                                             "text": json.dumps(payload, ensure_ascii=False)}]}]}}
    path = tmp_path / "batch-input.jsonl"
    path.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "in_progress", "input_path": str(path),
            "custom_ids": {line["custom_id"]: [q.id for q in questions]}}


def _questions():
    return [QuestionItem(id="Q1", q_num="1", stem="Tim bơm máu ở đâu?",
                         options=["A. Tâm thất trái", "B. Tâm thất phải"]),
            QuestionItem(id="Q2", q_num="2", stem="Phổi trao đổi khí?",
                         options=["A. Có", "B. Không"])]


def test_batch_content_diff_is_empty_when_content_matches(tmp_path):
    questions = _questions()
    state = _state(tmp_path, questions)
    assert pipeline._batch_content_diff(state, questions, config.load_settings()) == ""


def test_batch_content_diff_counts_changed_and_moved_questions(tmp_path):
    questions = _questions()
    state = _state(tmp_path, questions)
    questions[0].stem = "Tim bơm máu đi đâu?"
    message = pipeline._batch_content_diff(state, questions, config.load_settings())
    assert "1 câu đổi nội dung" in message and "Q1" in message
    assert "đổi nhóm" not in message

    questions[1].hint_group = 1
    message = pipeline._batch_content_diff(state, questions, config.load_settings())
    assert "1 câu đổi nhóm" in message and "Q2" in message


def test_batch_content_diff_without_saved_batch_input_is_silent(tmp_path):
    assert pipeline._batch_content_diff({"input_path": str(tmp_path / "missing.jsonl")},
                                        _questions(), config.load_settings()) == ""
