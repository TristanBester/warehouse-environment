# Demo video

`warehouse_n10_8x.mp4` — the pretrained policy solving the unseen order
$R^{10}G^{10}B^{10}$ (30 products) zero-shot, played at 8x real time. The
policy was trained only on the $R^3G^3B^3$ order; the order shown here is
selected purely through the machine's initial counter configuration.

**Note on rendering:** this video uses the plain rendering mode — the fancy
warehouse scene (feed conveyors, shipping tray) is turned off. This is purely
cosmetic: the environment, physics, task, and policy are identical in both
modes; the scenes differ only in the decorative geometry drawn around the
same task. Run `python scripts/demo.py` to watch the same task live in the
GUI with fancy rendering enabled.
