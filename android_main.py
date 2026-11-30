"""Android entry point: the app starts this on a background thread (GodotApp.java), then the Godot game
connects to it on 127.0.0.1 exactly as on the PC. Chaquopy extracts the data files next to this file."""
import os


def run():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))     # brain.py and sim.py use relative paths
    os.makedirs('recordings', exist_ok=True)
    import server
    server.main()
