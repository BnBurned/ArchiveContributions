from archive.context.assembler import LIMBO_HEADER, LIMBO_NOTE, STM_HEADER, assemble, frame_tokens
from archive.context.budget import PROFILES, compute_budget
from archive.tokens import CharTokenCounter


def test_layout_golden():
    c = CharTokenCounter()
    b = compute_budget(PROFILES["small-8k"], frame_tokens("Task: x (id=t)", c))
    pack = assemble("Task: x (id=t)", "[concept] a (id=a)", ["a"], b, c)
    assert pack.text == (
        f"{STM_HEADER}\nTask: x (id=t)\n\n{LIMBO_HEADER}\n{LIMBO_NOTE}\n[concept] a (id=a)"
    )
    assert pack.limbo_ids == ("a",) and pack.stm_text == "Task: x (id=t)"
    assert pack.budget == b


def test_tokens_add_up():
    # ceil-based counting: frame + body may round up by at most 1 token
    c = CharTokenCounter()
    stm, body = "Task: y (id=t)\nPlan:\n  1. [todo] z (id=s1)", "x" * 997
    pack = assemble(stm, body, [], compute_budget(PROFILES["tiny-4k"], 10), c)
    lo = frame_tokens(stm, c) + c.count(body) - 1
    assert lo <= pack.tokens <= frame_tokens(stm, c) + c.count(body)
