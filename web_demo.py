"""
Web Dashboard Demo — Quick starter to test the dashboard independently.
"""
import time
import threading
import subprocess
import webbrowser
import os
import sys

import config


def start_web_demo():
    """Start the web dashboard demo."""
    print("🌐 Web Dashboard Demo Starting...")
    print("=" * 50)

    try:
        print("1. Starting web server...")
        server_process = subprocess.Popen(
            [sys.executable, "web_server.py"],
            cwd=os.getcwd(),
        )

        time.sleep(3)

        print("2. Dashboard ready!")
        print("3. Opening browser...")

        webbrowser.open(f"http://localhost:{config.WEB_PORT}")

        print("\n📊 Dashboard Info:")
        print(f"- URL: http://localhost:{config.WEB_PORT}")
        print("- Chart 1: Sensor Average Temperatures (Top Left)")
        print("- Chart 2: Selected Sensor — Last 6 Values (Top Right)")
        print("- Chart 3: All Sensors — Last 3 Values (Bottom)")
        print("- Normal values: Blue  |  Anomalies: Red")
        print("- Data refreshes every 5 seconds")

        print("\n✅ Dashboard is running!")
        print("Press Ctrl+C to stop.")

        try:
            server_process.wait()
        except KeyboardInterrupt:
            print("\n🛑 Demo stopped.")
            server_process.terminate()

    except Exception as e:
        print(f"❌ Demo error: {e}")


if __name__ == "__main__":
    start_web_demo()
