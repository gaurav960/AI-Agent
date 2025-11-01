# AI Interview Prep Agent

An intelligent interview preparation tool that analyzes job descriptions and resumes to generate tailored interview questions and conduct mock interviews.

## Features

- **Job Description Analysis**: Extract key skills, responsibilities, and requirements
- **Resume Analysis**: Compare candidate profiles against job requirements
- **Question Generation**: Create tailored interview questions (easy/medium/hard)
- **Mock Interview Mode**: Conduct step-by-step interviews with AI scoring
- **Session Memory**: Save and retrieve past interview sessions

## Setup

### 1. Install Dependencies

```bash
# Activate virtual environment
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac

# Install required packages
pip install -r requirements.txt
```

### 2. Configure OpenAI API Key

You need a valid OpenAI API key to use this application.

**Option A: Use the setup script (Recommended)**
```bash
python setup_env.py
```

**Option B: Set environment variable manually**
```bash
# Windows
set OPENAI_API_KEY=your_api_key_here

# Linux/Mac
export OPENAI_API_KEY=your_api_key_here
```

**Option C: Create .env file**
Create a `.env` file in the project root with:
```
OPENAI_API_KEY=your_api_key_here
```

### 3. Run the Application

```bash
streamlit run ai_agent.py
```

The application will be available at `http://localhost:8501`

## Usage

1. **Upload Documents**: Upload job description and resume (text or PDF)
2. **Analyze**: Click "Analyze & Generate Interview Plan" to process the documents
3. **Review**: Check the generated questions and analysis
4. **Mock Interview**: Use the mock interview mode to practice
5. **Save Sessions**: Save successful sessions for future reference

## File Structure

```
AIAgent/
├── ai_agent.py          # Main application
├── setup_env.py         # API key setup script
├── .env                 # Environment variables (created after setup)
├── .gitignore          # Git ignore file
├── interview_memory/   # Saved interview sessions
└── README.md           # This file
```

## Security Notes

- Never commit your `.env` file to version control
- The `.gitignore` file is configured to exclude sensitive files
- API keys are stored locally and not transmitted to any external services

## Troubleshooting

### API Key Issues
- Ensure your OpenAI API key is valid and has sufficient credits
- Check that the API key starts with `sk-`
- Verify the key is set in your environment or `.env` file

### Dependencies
- Make sure all required packages are installed in your virtual environment
- If you encounter import errors, try reinstalling the requirements

### PDF Support
- Install `pdfplumber` for PDF file support: `pip install pdfplumber`
