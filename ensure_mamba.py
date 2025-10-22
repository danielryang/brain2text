#!/usr/bin/env python3
"""
Simple script to check if Mamba SSM is working.
"""

def main():
    try:
        import mamba_ssm
        print("✅ Mamba SSM is available")
        return True
    except ImportError:
        print("❌ Mamba SSM not available")
        print("Run: docker-compose up -d")
        return False

if __name__ == "__main__":
    main()
