---
name: Roll result
about: Post the JSON line from one run of roll.py
title: "roll: <CPU model name>"
labels: roll
---

This issue is public, and so is your GitHub name on it. The JSON line goes in whole, so all of it is public too: the label you gave the run, the trainer backend, steps, speed, final accuracy, the hashes, your CPU model (also in the title), usable CPU count, architecture, OS, your Python, numpy and numba versions, whether you used `--as-is`, and the values of six environment settings. If you'd rather not make any of that public, please don't post. The box line below is optional.

**The JSON line** (paste it whole, unedited):

```
<paste the line that starts with {"label" here>
```

**Verdict roll.py printed:** its last line, starting MATCH, INCONSISTENT or DIFFERENT. (The Claude Code skill's second opinion splits DIFFERENT into DIFFERENT_IN_TESTED_SETUP and DIFFERENT_OUTSIDE_TESTED_SETUP; either name is fine.)

**The box** (optional): provider and instance type, if you know them and are happy to share them (for example "Hetzner CX22" or "my old ThinkPad").

**Anything you changed:** leave empty if you followed the README as written. If roll.py printed a line starting `note: your environment had`, paste it here.
