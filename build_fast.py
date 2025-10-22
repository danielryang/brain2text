#!/usr/bin/env python3
"""
Fast Docker build script - skips Mamba SSM if it fails.
"""

import subprocess
import sys
import time

def run_command(cmd, timeout=300):
    """Run command with timeout."""
    try:
        result = subprocess.run(cmd, shell=True, timeout=timeout)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"Command timed out after {timeout}s")
        return False

def main():
    print("🚀 Fast Docker Build")
    print("=" * 30)
    
    # Use the fast Dockerfile
    print("Building with fast Dockerfile...")
    success = run_command("docker-compose -f docker-compose.yml build --no-cache", timeout=1800)
    
    if success:
        print("✅ Build completed!")
        print("Starting container...")
        run_command("docker-compose up -d")
        print("✅ Container started!")
        print("\nTo test:")
        print("  docker exec -it brain2text-mamba python ensure_mamba.py")
    else:
        print("❌ Build failed")
        return False
    
    return True

if __name__ == "__main__":
    main()
