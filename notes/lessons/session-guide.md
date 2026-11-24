# Session guide

How every session on this project runs. Ghost: read this at the start of each session and follow it.

## 0. Language
- Explain everything in plain English: short sentences, everyday words, an everyday comparison where it helps.
- Every new term gets a one-line plain meaning the first time it appears.
- Say what a piece of code is for (which part of the detector it is) before showing it.
- Lesson notes are written the same way: plain words first, maths only after.

## 1. Start (2 minutes)
- Recap where we stopped (last session's notes in `notes/sessions/`).
- Check anything left open (unanswered questions, unpushed commits, `git status`).
- Agree on a short plan for the session: a few steps, one line each.

## 2. Lesson first
Before any code, teach the concepts the session needs:
- intuition in plain words, then only the maths that's needed, plus a small worked example
- why we're doing it this way and what the alternatives are
- check questions, answered by me **before** moving on to code
- save or update the lesson notes in `notes/lessons/` at the end of the lesson part

## 3. Then code, in small steps
- One small piece at a time (about 3-25 lines) as ghost text.
- Each step: a quick reminder of which lesson idea it uses, how to run it, what I should see, and one question.
- Keep the program runnable after every step.
- Design choices (parameters, shapes, names) explained when they appear.

## 4. Improving things
- Measure a baseline first.
- Change one thing at a time, with a prediction before and a comparison after.
- Keep a small results table.

## 5. Finish
- `git status`: read the list, then `git add .`, `git commit -m "..."`, `git push`.
- Update the lesson notes with anything new from the code part (results, gotchas).
- Write down the next step.

## Run commands (macOS / zsh)
- Activate the env: `source BlackswanSpace/bin/activate`
- Run scripts from the project root: `python3 scripts/NN_name.py`
- Rebuild the env elsewhere: `pip install -r requirements.txt`
