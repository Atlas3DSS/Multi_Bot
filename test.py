#!/usr/bin/env python3
"""
Quick token test script
Save as test_tokens.py and run: python test_tokens.py
"""

import os
import asyncio
import discord
from dotenv import load_dotenv

load_dotenv()

async def test_token(token, bot_name):
    """Test if a single token works"""
    if not token:
        print(f"❌ {bot_name}: No token provided")
        return False
    
    try:
        # Create a minimal client
        intents = discord.Intents.default()
        client = discord.Client(intents=intents)
        
        @client.event
        async def on_ready():
            print(f"✅ {bot_name}: Successfully logged in as {client.user}")
            await client.close()
        
        # Try to login
        await client.start(token.strip())
        return True
        
    except discord.LoginFailure:
        print(f"❌ {bot_name}: Invalid token")
        return False
    except Exception as e:
        print(f"❌ {bot_name}: Error - {e}")
        return False

async def main():
    """Test all tokens"""
    tokens = {
        "TOMMY": os.environ.get('TOMMY_BOT_TOKEN', ''),
        "BOB": os.environ.get('BOB_BOT_TOKEN', ''),
        "CLAUDE": os.environ.get('CLAUDE_BOT_TOKEN', ''),
        "GEORGE": os.environ.get('GEORGE_BOT_TOKEN', ''),
    }
    
    for name, token in tokens.items():
        print(f"\nTesting {name}...")
        await test_token(token, name)
        await asyncio.sleep(1)  # Brief delay between tests

if __name__ == "__main__":
    asyncio.run(main())
