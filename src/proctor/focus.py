"""Detects when the candidate switches to another tab, window or app."""
import sys

GA_ROOT = 2  # GetAncestor flag: the top-level window


def exam_window_is_active(tk_root) -> bool:
    """True if the exam window is the window the user is currently working in."""
    if sys.platform == "win32":
        import ctypes
        user32 = ctypes.windll.user32
        foreground = user32.GetAncestor(user32.GetForegroundWindow(), GA_ROOT)
        exam = user32.GetAncestor(tk_root.winfo_id(), GA_ROOT)
        return foreground == exam
    # Other systems: fall back to Tk's own focus tracking
    return tk_root.focus_displayof() is not None
