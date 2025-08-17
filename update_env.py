#!/usr/bin/env python3
"""
Script to update .env file with LangSmith configuration.
"""

import os

def update_env_file():
    """Update .env file with LangSmith configuration."""
    
    # Read current .env file
    env_file = ".env"
    if not os.path.exists(env_file):
        print("❌ .env file not found!")
        return
    
    with open(env_file, 'r') as f:
        content = f.read()
    
    # Check if LangSmith variables already exist
    if "LANGSMITH_API_KEY" in content:
        print("✅ LANGSMITH_API_KEY already exists in .env file")
    else:
        # Add LangSmith configuration
        langsmith_config = """
# LangSmith Configuration (for monitoring and evaluation)
LANGSMITH_API_KEY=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
LANGSMITH_PROJECT=Project1"""
        
        with open(env_file, 'a') as f:
            f.write(langsmith_config)
        
        print("✅ Added LangSmith configuration to .env file")
    
    # Verify the configuration
    print("\n📋 Current .env file contents:")
    with open(env_file, 'r') as f:
        print(f.read())

if __name__ == "__main__":
    update_env_file()
