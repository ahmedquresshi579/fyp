# EduBoard AI (FYP-I Prototype)

EduBoard AI is a gesture-controlled whiteboard. A teacher writes in the air in
front of a webcam, and the writing appears on a virtual whiteboard on the
screen. The board can then be turned into study notes with a Gemini AI model.

This repository holds the FYP-I prototype (about 30% of the project): the
gesture whiteboard and handwriting reading. It is a Python desktop app and
will be rebuilt as a browser app in FYP-II.

## What it does
- Hand tracking with MediaPipe Hands
- Pinch to draw, open hand to lift the pen
- Eraser tool, text box, undo and redo, shapes, colours and pen sizes
- Prepare Notes: sends the board to Gemini and saves study notes as Markdown
  and JSON in the notes_out folder

## Files
- main.py: the whiteboard app
- camera.py: webcam handling
- llm_ocr.py: Gemini handwriting reading and note generation
- text_render.py: text drawing on the board
- analyze_test.py: reads the test logs and prints the result tables
- logs, logs_after, logs_repeat*, run1 to run3: test logs and results
- samples: sample boards and their outputs

## Requirements
- Python 3
- A webcam
- Internet connection (only needed for Prepare Notes)
- Python packages: opencv-python, mediapipe, google-genai

## Setup
1. Create and activate a virtual environment:
   python -m venv venv
   venv\Scripts\activate
2. Install the packages:
   pip install opencv-python mediapipe google-genai
3. Create a file named .env in the project folder and add your Gemini key:
   GEMINI_API_KEY=your-key-here
   Do not upload this file to GitHub.

## Run
python main.py

## Keys
- Z: undo
- Y: redo
- T: text
- S: save
- C: clear
- Q: quit

## Tests
The test results are described in Chapter 4 of the FYP-I report. To print the
result tables from the logs, run:
python analyze_test.py

## Limits
- This is a prototype, so speed and gesture results must be measured again on
  the browser version.
- Prepare Notes needs an internet connection.
- AI-generated notes can contain mistakes and must be checked by a person.

## Project
Final Year Project, COMSATS University Islamabad, Computer Science.
Team: Ahmad Mustafa, Iffat Batool, M. Ahmed Anjum
