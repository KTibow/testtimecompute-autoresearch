"""Elo-ranked idea pre-planning & evolution tournament (supports both Upfront mode and On-Demand Tool mode)."""

from __future__ import annotations

import concurrent.futures
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

from ttc_autoresearch.harness.agent import RunTracker
from ttc_autoresearch.inferhub import InferHubClient, new_session_id


@dataclass
class Idea:
    idea_id: str
    title: str
    mechanism: str
    plan: str
    elo: float = 1200.0
    wins: int = 0
    losses: int = 0
    critiques: list[str] = field(default_factory=list)


def _extract_json_block(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try finding outermost [...] or {...}
        for open_c, close_c in [("[", "]"), ("{", "}")]:
            i = text.find(open_c)
            j = text.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    pass
    return None


def _update_elo(winner: Idea, loser: Idea, k: float = 32.0) -> None:
    ea = 1.0 / (1.0 + 10.0 ** ((loser.elo - winner.elo) / 400.0))
    eb = 1.0 - ea
    winner.elo += k * (1.0 - ea)
    loser.elo += k * (0.0 - eb)
    winner.wins += 1
    loser.losses += 1


def run_elo_tournament(
    *,
    client: InferHubClient,
    tracker: RunTracker,
    model: str,
    reasoning_effort: str,
    problem_context: str,
    n_ideas: int = 8,
    rounds: int = 2,
    evolve: bool = True,
    seed: int = 42,
    agent_id: str = "elo_planner",
) -> dict[str, Any]:
    """Generate diverse candidate research ideas, rank via pairwise Swiss Elo debates, and optionally evolve top ideas."""
    rng = random.Random(seed)
    sid = new_session_id()

    # 1. Generate M genuinely diverse candidate approaches (in batches of up to 8 for quality)
    ideas: list[Idea] = []
    batch_size = min(8, n_ideas)
    n_batches = math.ceil(n_ideas / batch_size)
    existing_titles: list[str] = []

    for b in range(n_batches):
        need = min(batch_size, n_ideas - len(ideas))
        avoid_txt = (
            f"\nAlready proposed (MUST be structurally distinct from these!):\n- " + "\n- ".join(existing_titles)
            if existing_titles
            else ""
        )
        gen_prompt = (
            f"You are a world-class research strategist. Given the following engineering/algorithmic challenge:\n\n"
            f"{problem_context}\n{avoid_txt}\n\n"
            f"Propose EXACTLY {need} genuinely distinct, concrete, high-upside technical approaches/architectures. "
            f"Spread across orthogonal paradigms (algorithmic breakthroughs, mathematical reformulations, data structures, "
            f"systems/memory/compilation tricks, hybrid heuristics).\n"
            f"Return ONLY a JSON array of {need} objects, each with keys: "
            f"`title` (short), `mechanism` (core technical idea & why it beats naive methods), "
            f"`plan` (step-by-step concrete implementation & verification blueprint)."
        )
        resp = client.chat(
            model,
            [{"role": "user", "content": gen_prompt}],
            reasoning_effort=reasoning_effort,
            strict_reasoning=True,
            max_tokens=32768,
            max_retries=10,
            session_id=sid,
        )
        tracker.record_llm(agent_id, resp, tag="elo_generate")
        parsed = _extract_json_block(resp.content)
        if isinstance(parsed, list):
            for item in parsed[:need]:
                if isinstance(item, dict) and item.get("title"):
                    idx = len(ideas) + 1
                    idea = Idea(
                        idea_id=f"I{idx}",
                        title=str(item.get("title", f"Idea {idx}")),
                        mechanism=str(item.get("mechanism", "")),
                        plan=str(item.get("plan", "")),
                    )
                    ideas.append(idea)
                    existing_titles.append(idea.title)
        if len(ideas) >= n_ideas:
            break

    if len(ideas) < 2:
        return {"ideas": [], "summary_markdown": "Elo tournament failed to generate >=2 parseable ideas."}

    def judge_pair(a: Idea, b: Idea) -> tuple[Idea, Idea, str]:
        # Randomize A/B presentation order to eliminate position bias!
        swap = rng.random() < 0.5
        first, second = (b, a) if swap else (a, b)
        j_prompt = (
            f"You are a rigorous technical referee evaluating two competing research proposals for this task:\n\n"
            f"{problem_context[:3500]}\n\n"
            f"=== PROPOSAL A: {first.title} ===\nMechanism: {first.mechanism}\nPlan: {first.plan}\n\n"
            f"=== PROPOSAL B: {second.title} ===\nMechanism: {second.mechanism}\nPlan: {second.plan}\n\n"
            f"Critique both proposals ruthlessly on: (1) expected quantitative score ceiling, (2) exactness/bug risk, "
            f"(3) runtime feasibility, and (4) generality to unseen/hidden test cases.\n"
            f"Return ONLY JSON: {{\"winner\": \"A\" or \"B\", \"rationale\": \"2-3 sentence concrete technical reason\", "
            f"\"weakness_of_winner\": \"1 sentence key risk to fix\"}}"
        )
        r = client.chat(
            model,
            [{"role": "user", "content": j_prompt}],
            reasoning_effort=reasoning_effort,
            strict_reasoning=True,
            max_tokens=16384,
            max_retries=10,
            session_id=new_session_id(),
        )
        tracker.record_llm(agent_id, r, tag="elo_judge")
        parsed = _extract_json_block(r.content) or {}
        pick = str(parsed.get("winner", "A")).strip().upper()
        rationale = str(parsed.get("rationale", ""))
        weakness = str(parsed.get("weakness_of_winner", ""))
        if pick.startswith("B"):
            win, lose = second, first
        else:
            win, lose = first, second
        if weakness:
            win.critiques.append(weakness)
        return win, lose, rationale

    matches_log: list[dict[str, Any]] = []

    # 2. Swiss-system Elo tournament rounds (parallelized pairwise judging within each round!)
    for rnd in range(rounds):
        ordered = sorted(ideas, key=lambda x: (-x.elo, rng.random()))
        pairs = [(ordered[i], ordered[i + 1]) for i in range(0, len(ordered) - 1, 2)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(pairs)))) as pool:
            futs = [(a, b, pool.submit(judge_pair, a, b)) for a, b in pairs]
            for a, b, fut in futs:
                win, lose, rat = fut.result()
                _update_elo(win, lose)
                matches_log.append({
                    "round": rnd + 1, "a": a.idea_id, "b": b.idea_id,
                    "winner": win.idea_id, "rationale": rat[:220],
                })

    # 3. Optional Evolution / Crossover round: synthesize 2 evolved hybrids from top contenders + critiques
    if evolve and len(ideas) >= 4:
        top3 = sorted(ideas, key=lambda x: -x.elo)[:3]
        top_txt = "\n\n".join(
            f"[{x.idea_id} Elo={x.elo:.0f}] {x.title}\nMechanism: {x.mechanism}\nPlan: {x.plan}\nCritiques: {x.critiques}"
            for x in top3
        )
        ev_prompt = (
            f"Based on our Elo tournament for this task:\n{problem_context[:2500]}\n\n"
            f"Here are the top 3 surviving approaches and the referee's critiques:\n{top_txt}\n\n"
            f"Synthesize EXACTLY 2 superior EVOLVED approaches that combine the highest-leverage strengths of the leaders "
            f"while explicitly fixing their weaknesses.\n"
            f"Return ONLY a JSON array of 2 objects with keys `title`, `mechanism`, `plan`."
        )
        r_ev = client.chat(
            model,
            [{"role": "user", "content": ev_prompt}],
            reasoning_effort=reasoning_effort,
            strict_reasoning=True,
            max_tokens=32768,
            max_retries=10,
            session_id=sid,
        )
        tracker.record_llm(agent_id, r_ev, tag="elo_evolve")
        ev_parsed = _extract_json_block(r_ev.content)
        evolved: list[Idea] = []
        if isinstance(ev_parsed, list):
            for item in ev_parsed[:2]:
                if isinstance(item, dict) and item.get("title"):
                    idx = len(ideas) + 1
                    e = Idea(
                        idea_id=f"E{idx}",
                        title=str(item["title"]),
                        mechanism=str(item.get("mechanism", "")),
                        plan=str(item.get("plan", "")),
                        elo=top3[0].elo,  # seed at current top Elo so it faces the leaders!
                    )
                    ideas.append(e)
                    evolved.append(e)
        # Play evolved contenders against top-2 originals
        for e in evolved:
            for champ in top3[:2]:
                win, lose, rat = judge_pair(e, champ)
                _update_elo(win, lose)
                matches_log.append({
                    "round": rounds + 1, "a": e.idea_id, "b": champ.idea_id,
                    "winner": win.idea_id, "rationale": rat[:220],
                })

    ranked = sorted(ideas, key=lambda x: -x.elo)
    lines = ["## Elo-Ranked Research Plan Tournament Results\n"]
    for rank, idea in enumerate(ranked, 1):
        lines.append(f"{rank}. **{idea.title}** ({idea.idea_id}, Elo={idea.elo:.0f}, W-L={idea.wins}-{idea.losses})")
    lines.append("\n### Top-Ranked Blueprint (#1)")
    top1 = ranked[0]
    lines.append(f"**{top1.title}**\n- Mechanism: {top1.mechanism}\n- Plan: {top1.plan}")
    if top1.critiques:
        lines.append(f"- Risks to watch: {'; '.join(top1.critiques[:3])}")
    if len(ranked) >= 2:
        top2 = ranked[1]
        lines.append("\n### Runner-Up / Complementary Backup (#2)")
        lines.append(f"**{top2.title}**\n- Mechanism: {top2.mechanism}\n- Plan: {top2.plan}")

    return {
        "n_ideas": len(ideas),
        "n_matches": len(matches_log),
        "leaderboard": [
            {"id": x.idea_id, "title": x.title, "elo": round(x.elo, 1), "wins": x.wins, "losses": x.losses}
            for x in ranked
        ],
        "matches": matches_log,
        "summary_markdown": "\n".join(lines),
    }
