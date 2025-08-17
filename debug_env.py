#!/usr/bin/env python3
"""
Debug script to check environment variable loading.
"""

import os
from dotenv import load_dotenv

print("🔍 Debugging Environment Variables")
print("=" * 40)

# Check if .env file exists
env_file = ".env"
if os.path.exists(env_file):
    print(f"✅ .env file found: {env_file}")
    print(f"📁 File size: {os.path.getsize(env_file)} bytes")
else:
    print(f"❌ .env file NOT found: {env_file}")
    print("   Please create it from env_example.txt")

# Load environment variables
print("\n🔄 Loading environment variables...")
load_dotenv()

# Check specific variables
print("\n📋 Environment Variables Status:")
print("-" * 30)

# OpenAI
openai_key = os.getenv("OPENAI_API_KEY")
if openai_key:
    print(f"✅ OPENAI_API_KEY: {'*' * 10}{openai_key[-4:] if len(openai_key) > 4 else '****'}")
else:
    print("❌ OPENAI_API_KEY: NOT SET")

# OpenWeather
weather_key = os.getenv("OPENWEATHER_API_KEY")
if weather_key:
    print(f"✅ OPENWEATHER_API_KEY: {'*' * 10}{weather_key[-4:] if len(weather_key) > 4 else '****'}")
else:
    print("❌ OPENWEATHER_API_KEY: NOT SET")

# LangSmith
langsmith_key = os.getenv("LANGSMITH_API_KEY")
if langsmith_key:
    print(f"✅ LANGSMITH_API_KEY: {'*' * 10}{langsmith_key[-4:] if len(langsmith_key) > 4 else '****'}")
else:
    print("⚠️  LANGSMITH_API_KEY: NOT SET (optional)")

print("\n🔧 Troubleshooting Steps:")
print("1. Make sure .env file exists in the same directory")
print("2. Check that .env file contains the correct API keys")
print("3. Verify no extra spaces or quotes around the values")
print("4. Make sure the file is saved with UTF-8 encoding")

# Show current working directory
print(f"\n📁 Current working directory: {os.getcwd()}")

# List files in current directory
print("\n📂 Files in current directory:")
try:
    files = os.listdir(".")
    for file in files:
        if file.startswith(".") or file.endswith((".txt", ".py", ".md")):
            print(f"   {file}")
except Exception as e:
    print(f"   Error listing files: {e}")
