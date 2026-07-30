"""🐍 Self-Learning Snake Agent — Streamlit Dashboard.

Pages:
    1. 🧠 Live Demo      run episodes, scrub through frames
    2. 📊 Stats          recent games, reward curve, death breakdown
    3. 🔬 Error Analysis recommendations from past mistakes
    4. 🔁 Replays        load any past episode and replay step by step

Run:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path so `shared`, `v1_snake_rl`,
# `v2_memory` resolve regardless of where streamlit is launched from.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import time

import numpy as np
import pandas as pd
import streamlit as st

from shared.paths import all_models, MODELS_DIR, games_db_path, LOGS_DIR
from v1_snake_rl import config as cfg
from v1_snake_rl.env import SnakeEnv
from v2_memory.store import MemoryStore, MemoryEnvWrapper
from v2_memory.error_analyzer import ErrorAnalyzer
from v3_smart.hamiltonian import HamiltonianPolicy, hamiltonian_path

LOG_DIR = LOGS_DIR

st.set_page_config(
    page_title="🐍 Snake RL — Self-Learning Agent",
    page_icon="🐍",
    layout="wide",
)

# ----------------------- Custom CSS ----------------------- #
st.markdown(
    """
    <style>
        .main-header { font-size: 2.4rem; font-weight: 800; color: #6ee7b7;
                       margin-bottom: 0; }
        .sub-header  { font-size: 1rem;  color: #94a3b8; margin-bottom: 1.5rem; }
        .stat-card   { background: #0f172a; padding: 1rem 1.2rem; border-radius: 12px;
                       border: 1px solid #1e293b; }
        .stat-label  { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase;
                       letter-spacing: 0.05em; }
        .stat-value  { color: #f1f5f9; font-size: 1.6rem; font-weight: 700; }
        .recommendation { background: #1e293b; border-left: 4px solid #f59e0b;
                          padding: 0.8rem; border-radius: 6px; margin: 0.4rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_store() -> MemoryStore:
    return MemoryStore(games_db_path())


def _stat(label: str, value) -> None:
    st.markdown(
        f'<div class="stat-card">'
        f'  <div class="stat-label">{label}</div>'
        f'  <div class="stat-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_models() -> list[Path]:
    """List every trained ``*.zip`` checkpoint under ``models/``."""
    return all_models()


# ====================================================================== #
# Sidebar
# ====================================================================== #
with st.sidebar:
    st.markdown("### ⚙️ Config")
    grid_size = st.slider("Grid size", 6, 14, cfg.GRID_SIZE)
    model_path = MODELS_DIR / "ppo_snake.zip"
    has_model = model_path.exists()
    st.write(f"Model: {'✅ loaded' if has_model else '❌ not trained yet'}")
    if has_model:
        st.write(f"Size: {model_path.stat().st_size / 1e6:.1f} MB")
    if st.button("🔄 Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.markdown('<p class="main-header">🐍 Self-Learning Snake Agent</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">V1 — RL con PPO · V2 — Memoria, analisi errori, '
    'curriculum learning</p>',
    unsafe_allow_html=True,
)

tab_live, tab_stats, tab_analysis, tab_replay, tab_models = st.tabs(
    ["🧠 Live Demo", "📊 Stats", "🔬 Error Analysis", "🔁 Replays", "🤖 Models"]
)


# ====================================================================== #
# 1. Live Demo
# ====================================================================== #
with tab_live:
    st.subheader("Run the trained agent and watch game frames")
    store = get_store()

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        n_episodes = st.number_input("Episodes", min_value=1, max_value=200, value=5)
    with col2:
        deterministic = st.checkbox("Deterministic policy", value=True)
    with col3:
        run_now = st.button("▶️ Run & capture frames", type="primary",
                            use_container_width=True)

    if run_now:
        if not has_model:
            st.error("No trained model found. Run `python -m v1_snake_rl.train --fast` first.")
        else:
            from stable_baselines3 import PPO
            base_env = SnakeEnv(grid_size=grid_size)
            env = MemoryEnvWrapper(base_env, store)
            model = PPO.load(str(model_path))
            all_frames = []
            rewards = []
            scores = []

            prog = st.progress(0.0, text="Running…")
            for ep in range(int(n_episodes)):
                obs, info = env.reset()
                ep_reward, ep_steps = 0.0, []
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=deterministic)
                    obs, r, term, trunc, info = env.step(int(action))
                    ep_reward += float(r)
                    ep_steps.append(base_env.render())
                    done = term or trunc
                all_frames.append(ep_steps)
                rewards.append(ep_reward)
                scores.append(info.get("score", 0))
                prog.progress(
                    (ep + 1) / int(n_episodes),
                    text=f"Episode {ep + 1}/{int(n_episodes)} — score: {scores[-1]}",
                )
            env.close()
            prog.empty()

            st.session_state["live_frames"] = all_frames
            st.session_state["live_scores"] = scores
            st.session_state["live_rewards"] = rewards
            st.success(f"Captured {int(n_episodes)} episodes. "
                       f"Avg score: {np.mean(scores):.2f}, "
                       f"max: {max(scores)}, "
                       f"avg reward: {np.mean(rewards):.1f}")

    if "live_frames" in st.session_state:
        all_frames: list = st.session_state["live_frames"]
        scores: list = st.session_state["live_scores"]
        rewards: list = st.session_state["live_rewards"]
        ep_idx = st.slider("Episode", 0, len(all_frames) - 1, 0,
                           key="live_ep_slider")
        frames = all_frames[ep_idx]
        st.write(f"Episode #{ep_idx + 1} — score **{scores[ep_idx]}**, "
                 f"reward **{rewards[ep_idx]:.1f}**, "
                 f"{len(frames)} frames")
        frame_idx = st.slider("Frame", 0, max(0, len(frames) - 1), 0,
                              key="live_frame_slider")
        st.image(frames[frame_idx], width=min(640, 30 * grid_size + 40),
                 caption=f"step {frame_idx + 1}/{len(frames)}",
                 channels="RGB")

        # Export selected episode as GIF (downloadable).
        # Avoids keeping a Pillow.Image per frame in memory by streaming to BytesIO.
        try:
            from PIL import Image
            import io as _io
            pil_frames = [
                Image.fromarray(f).resize((240, 240), Image.NEAREST)
                for f in frames
            ]
            buf = _io.BytesIO()
            pil_frames[0].save(
                buf, format="GIF", save_all=True,
                append_images=pil_frames[1:], duration=120, loop=0,
            )
            st.download_button(
                label="⬇️ Download episode as GIF",
                data=buf.getvalue(),
                file_name=f"snake_ep{ep_idx + 1}_score{scores[ep_idx]}.gif",
                mime="image/gif",
                key=f"gif_dl_{ep_idx}_{len(pil_frames)}",
                use_container_width=True,
            )
        except Exception as e:  # pragma: no cover
            st.caption(f"GIF export unavailable: {e}")


# ====================================================================== #
# 2. Stats
# ====================================================================== #
with tab_stats:
    st.subheader("Memory store: what the agent remembers")
    store = get_store()
    df = store.recent_episodes(limit=200)

    if df.empty:
        st.info("No games saved yet. Run training or click ▶️ on Live Demo.")
    else:
        df["started_at"] = pd.to_datetime(df["started_at"], unit="s")
        c1, c2, c3, c4 = st.columns(4)
        with c1: _stat("Games", len(df))
        with c2: _stat(f"Avg score ({grid_size}x{grid_size})",
                        f"{df['score'].mean():.2f}")
        with c3: _stat("Success rate", f"{df['success'].mean():.1%}")
        with c4: _stat("Max score", int(df["score"].max()))

        st.divider()
        st.markdown("##### Score over recent games")
        st.line_chart(df.set_index("started_at")["score"], height=220)

        st.markdown("##### Death-cause breakdown")
        deaths = store.death_breakdown(window=200)
        if deaths:
            dd = pd.DataFrame(
                {"cause": list(deaths.keys()), "count": list(deaths.values())}
            ).set_index("cause")
            st.bar_chart(dd, height=220)

        st.markdown("##### Recent episodes")
        st.dataframe(
            df[["started_at", "grid_size", "score", "snake_length",
                "steps", "death_cause", "success"]]
            .head(40),
            use_container_width=True,
            hide_index=True,
        )


# ====================================================================== #
# 3. Error Analysis
# ====================================================================== #
with tab_analysis:
    st.subheader("What does the agent keep getting wrong?")
    store = get_store()
    analyzer = ErrorAnalyzer(store)
    report = analyzer.analyze()

    if report.total_games == 0:
        st.info("No data yet. Train or play first.")
    else:
        c1, c2 = st.columns(2)
        with c1: _stat("Games analyzed", report.total_games)
        with c2: _stat("Success rate", f"{report.success_rate:.1%}")

        c3, c4 = st.columns(2)
        with c3: _stat("Avg score", f"{report.avg_score:.2f}")
        with c4: _stat("Worst cause", report.worst_death)

        st.divider()
        st.markdown("##### Recommendations")
        if not report.recommendations:
            st.success("✅ No dominant failure pattern detected. Keep training!")
        for r in report.recommendations:
            st.markdown(f'<div class="recommendation">💡 {r}</div>',
                        unsafe_allow_html=True)

        st.divider()
        st.markdown("##### Death patterns by grid size")
        patterns = analyzer.death_patterns_by_grid()
        if not patterns.empty:
            st.dataframe(patterns, use_container_width=True, hide_index=True)


# ====================================================================== #
# 4. Replays
# ====================================================================== #
with tab_replay:
    st.subheader("Replay any past episode")
    store = get_store()
    episodes = store.last_n_episodes(n=50)
    if not episodes:
        st.info("No episodes saved yet.")
    else:
        labels = [
            f"#{e['id']:>5} · grid {e['grid_size']} · score {e['score']} · "
            f"{e['death_cause']} · {time.strftime('%H:%M:%S', time.localtime(e['started_at']))}"
            for e in episodes
        ]
        sel = st.selectbox("Pick an episode", range(len(labels)),
                           format_func=lambda i: labels[i])
        ep = episodes[sel]
        steps_df = store.get_steps(ep["id"])
        actions = steps_df["action"].tolist()
        rewards = steps_df["reward"].fillna(0).tolist()

        st.write(f"Episode #{ep['id']} — "
                 f"{ep['score']} foods · death `{ep['death_cause']}` · "
                 f"{len(steps_df)} steps")

        st.caption(
            "⚠️ Approximate replay: the env is re-seeded with the episode ID "
            "and re-runs the logged action sequence. Matches the original "
            "play-by-play exactly because SnakeEnv is seed-deterministic."
        )
        frame_idx = st.slider("Frame", 0, max(0, len(steps_df) - 1), 0,
                              key="replay_frame_slider")
        env = SnakeEnv(grid_size=ep["grid_size"], seed=ep["id"])
        env.reset()
        for i in range(frame_idx):
            env.step(int(actions[i + 1]) if (i + 1) < len(actions) else 0)
        frame = env.render()
        st.image(frame, width=min(640, 30 * ep["grid_size"] + 40),
                 caption=f"step {frame_idx + 1}/{len(steps_df)}",
                 channels="RGB")
        c1, c2, c3 = st.columns(3)
        c1.metric("Action", int(actions[frame_idx]))
        c2.metric("Reward", f"{rewards[frame_idx]:+.2f}")
        c3.metric("Cumulative reward",
                   f"{sum(rewards[: frame_idx + 1]):+.1f}")
        env.close()


# ====================================================================== #
# 5. Models — every checkpoint in the repo
# ====================================================================== #
with tab_models:
    st.subheader("🤖 Every trained model in this repo")
    models = get_models()
    if not models:
        st.info(
            "No trained models yet. Run any of:\n"
            "- `python -m v1_snake_rl.train --fast`\n"
            "- `python -m v3_smart.train_hamiltonian --grid 6`\n"
            "- `python -m v3_smart.train_multi --configs ppo_mlp ppo_cnn`\n"
        )
    else:
        from v3_smart.compare import _load_meta_or_infer
        rows = []
        for m in models:
            meta = _load_meta_or_infer(m)
            size_mb = m.stat().st_size / 1e6
            rows.append({
                "ID": m.parent.name + "/" + m.name,
                "Algo": meta.get("algo", "?"),
                "Arch": meta.get("arch", "?"),
                "Obs": meta.get("obs_type", "?"),
                "Size (MB)": round(size_mb, 2),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True)

        st.divider()
        st.markdown("##### 🛤️ Play a single model")
        chosen = st.selectbox(
            "Model", models,
            format_func=lambda p: f"{p.parent.name}/{p.name}",
        )

        if st.button("▶️ Play 5 episodes", key="play_chosen"):
            from v3_smart.compare import _load_meta_or_infer, _load_model, _make_env
            meta = _load_meta_or_infer(chosen)
            env_grid = st.number_input("Grid size for this run", 6, 14, cfg.GRID_SIZE)
            env = _make_env(meta, int(env_grid))
            model = _load_model(meta, chosen)
            scores = []
            frames_per_ep = []
            for _ in range(5):
                obs, info = env.reset()
                done = False
                ep_score = 0
                ep_frames = []
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = env.step(int(action))
                    ep_score += float(r)
                    ep_frames.append(env.render())
                    done = term or trunc
                scores.append(ep_score)
                frames_per_ep.append(ep_frames)
            env.close()
            st.success(f"Avg reward: {np.mean(scores):.1f} · best: {max(scores):.1f}")

        st.divider()
        st.markdown("##### 🧮 Watch the Hamiltonian cycle prior")
        st.caption(
            "The 'trick': a snake following this deterministic path never "
            "self-collides. Compare it to your trained agent on the same "
            "grid to see how much RL has to learn."
        )
        hc_grid = st.slider("Hamiltonian demo grid", 6, 12, 8,
                            key="hamiltonian_grid")
        if st.button("▶️ Run Hamiltonian walker", key="run_hamiltonian"):
            import time as _t
            base_env = SnakeEnv(grid_size=int(hc_grid), seed=0)
            base_env.reset(seed=0)
            policy = HamiltonianPolicy(base_env)
            ep_score, frames = 0.0, []
            done = False
            obs = None
            for _ in range(int(hc_grid) * int(hc_grid) * 2):
                if not done:
                    action, _ = policy.predict()
                    obs, r, term, trunc, info = base_env.step(int(action))
                    ep_score += float(r)
                    frames.append(base_env.render())
                    done = term or trunc
            base_env.close()
            st.write(f"Hamiltonian walker — score **{ep_score:.0f}**, "
                     f"death `{base_env.death_cause or 'alive'}`, "
                     f"{len(frames)} frames")
            if frames:
                frame_idx = st.slider("Frame", 0, len(frames) - 1, 0,
                                      key="hamiltonian_frame")
                st.image(frames[int(frame_idx)], width=min(360, 30 * int(hc_grid)),
                         caption=f"step {int(frame_idx) + 1}/{len(frames)}",
                         channels="RGB")
