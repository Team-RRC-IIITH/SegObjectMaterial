"""
Resolve per-scene paths without letting an absolute flag silently escape --scene.

`os.path.join(scene_dir, value)` returns `value` unchanged when it is absolute,
discarding scene_dir entirely. Every point-cloud script builds its depth, mask
and camera paths that way, and the shipped .sh wrappers pass ABSOLUTE paths that
hardcode one scene. So changing --scene while leaving those flags alone silently
kept reading the old scene's geometry, masks and camera -- while the output
filename dutifully used the new scene id, making several scenes appear to
produce byte-identical results.

The defaults ("depth", "mask", "scene_camera.json") are already correct and
scene-relative, so the right answer is almost always to pass nothing at all.
"""

import os


def resolve_scene_path(scene_dir, value, flag):
    """
    Join `value` onto `scene_dir`, refusing an absolute path from another scene.

    An absolute path is accepted only if it genuinely lives inside scene_dir --
    that is harmless and sometimes convenient. Anything else is a mistake worth
    stopping for, because the alternative is a plausible-looking point cloud
    built from the wrong scene.
    """
    resolved = os.path.join(scene_dir, value)

    if os.path.isabs(value):
        scene_real = os.path.realpath(scene_dir)
        value_real = os.path.realpath(value)
        if os.path.commonpath([scene_real, value_real]) != scene_real:
            raise SystemExit(
                f"\n{flag} is an absolute path outside the scene selected by --scene.\n"
                f"  --scene resolves to : {scene_real}\n"
                f"  {flag} points at    : {value_real}\n\n"
                f"os.path.join() drops the scene directory when the second argument is\n"
                f"absolute, so this would read the OTHER scene's data while naming the\n"
                f"output after --scene. That is how several scenes end up producing\n"
                f"identical results.\n\n"
                f"Fix: drop {flag} entirely (the default is already scene-relative and\n"
                f"correct), or pass just the folder name, e.g. {flag} depth\n"
            )

    return resolved
