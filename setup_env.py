"""
Setup script to help configure the OpenAI API key for the AI Interview Prep Agent.
Run this script to set up your environment variable.
"""

import os
import getpass

def setup_openai_key():
    print("AI Interview Prep Agent - API Key Setup")
    print("=" * 50)
    print()
    print("You need to set up your OpenAI API key to use this application.")
    print("You can get your API key from: https://platform.openai.com/account/api-keys")
    print()
    
    # Get API key from user
    api_key = getpass.getpass("Enter your OpenAI API key (it will be hidden): ").strip()
    
    if not api_key:
        print("ERROR: No API key provided. Exiting.")
        return False
    
    if not api_key.startswith('sk-'):
        print("WARNING: API key doesn't start with 'sk-'. Please verify it's correct.")
        confirm = input("Continue anyway? (y/n): ").lower()
        if confirm != 'y':
            return False
    
    # Set environment variable for current session
    os.environ['OPENAI_API_KEY'] = api_key
    
    # Create a .env file for future use
    with open('.env', 'w') as f:
        f.write(f"OPENAI_API_KEY={api_key}\n")
    
    print("SUCCESS: API key set successfully!")
    print("Created .env file for future use.")
    print()
    print("You can now run the application with:")
    print("  streamlit run ai_agent.py")
    print()
    print("Note: The API key is stored in .env file. Make sure to add .env to your .gitignore")
    print("if you plan to share this code.")
    
    return True

if __name__ == "__main__":
    setup_openai_key()
