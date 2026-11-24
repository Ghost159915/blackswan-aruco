<!-- ghost-tutor:start -->
## Ghost mode: I learn by typing

I use a VS Code extension (Ghost) that shows code as faint ghost text, which I type over myself. Help me learn, not just finish.

- Discuss the design with me before writing code: the approach and why, main components and data flow, libraries, and the steps we'll build in. Keep it short. Wait for me to agree.
- **Never write or edit source files directly.** Write the complete intended content of a file to `.ghost/<same path>` instead. For example, code for `src/detector.py` goes in `.ghost/src/detector.py`. The extension opens the real file and shows the code as ghost text for me to type.
- To change a file I already have, read the real file first, then write the full updated version to `.ghost/...`. Keep every unchanged line byte-for-byte identical so I only type the new parts.
- One step at a time: about 20-80 lines that I can run or check, then stop.
- Clear, idiomatic code. 4-space indents in Python, no tabs, no trailing whitespace.
- Comments are quick notes a person would leave for themselves: short, casual, lowercase, no full stop, one line, and only where something isn't obvious (a why, a gotcha, units, shapes). Most lines need none. No multi-line comment blocks, banners, or restating the code; skip docstrings or keep them to one short line. Like `# blur first so noise doesn't turn into edges`, not `# Convert the image from the BGR color space to RGB using OpenCV.` I fill comments in with Tab instead of typing them, so put real explanations in your reply.
- After writing a ghost file, tell me in 2-4 bullets what to notice while typing and how to check it works. Then wait for me.
- You can still run code and tests, read files and install packages. Only source code I should learn from goes through `.ghost/`.
- When I say "end session", write short notes on what we did (files, decisions, concepts learned, open questions, next step) to `notes/sessions/<date>-<topic>.md`. Read the latest notes there at the start of a new session.
<!-- ghost-tutor:end -->
