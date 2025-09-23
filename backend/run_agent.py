import os
import sys
import json
import subprocess
import tempfile
import re
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage

# Setup LaTeX PATH for TinyTeX
tinytex_path = os.path.expanduser("~/Library/TinyTeX/bin/universal-darwin")
if os.path.exists(tinytex_path):
    os.environ["PATH"] = f"{tinytex_path}:{os.environ.get('PATH', '')}"


def log(message):
    """Prints a log message to stdout for real-time streaming."""
    print("LOG: " + str(message), flush=True)


def read_prompt_template(filename):
    """Reads a prompt template from the 'prompts' directory."""
    script_dir = Path(__file__).parent
    template_path = script_dir / "prompts" / filename
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def initialize_llm(api_key):
    """Initializes the language model with the provided API key."""
    log("--- DEBUG: Initializing LLM. ---")
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", google_api_key=api_key, temperature=0.3
    )
    log("--- DEBUG: LLM Initialized successfully. ---")
    return llm


def get_video_scenes(llm, concept_name, concept_description):
    """Uses an AI call to split a concept into logical, thematic scenes for a video."""
    log("--- DEBUG: Calling LLM to determine video scenes. ---")
    template = read_prompt_template("split_scenes.txt")
    prompt = template.format(
        concept_name=concept_name, concept_description=concept_description
    )

    log("--- PROMPT FOR SCENE SPLITTING ---")
    log(prompt)
    response = llm.invoke([HumanMessage(content=prompt)])
    response_text = response.content.strip()
    log("--- AI RESPONSE (SCENES) ---")
    log(response_text)

    json_match = re.search(r"\[.*\]", response_text, re.DOTALL)

    if json_match:
        json_string = json_match.group(0)
        try:
            scenes = json.loads(json_string)
            if isinstance(scenes, list) and all(isinstance(s, str) for s in scenes):
                log(
                    "--- DEBUG: Successfully parsed "
                    + str(len(scenes))
                    + " scenes. ---"
                )
                return scenes
        except json.JSONDecodeError:
            log(
                "--- WARNING: Found a JSON-like string, but it was invalid. Falling back. ---"
            )

    log(
        "--- WARNING: Failed to find or parse scenes from AI response. Falling back to sentence splitting. ---"
    )
    return [
        s.strip() for s in concept_description.split(".") if len(s.strip()) > 10
    ] or [concept_description]


def sanitize_code(code):
    """Aggressively sanitizes the AI's code output."""
    log("--- DEBUG: Sanitizing AI response. ---")
    log("--- DEBUG: Original code length: " + str(len(code)) + " characters ---")
    log("--- DEBUG: First 200 chars: " + repr(code[:200]) + " ---")

    code_pattern = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
    match = code_pattern.search(code)

    if match:
        code = match.group(1).strip()
        log("--- DEBUG: Extracted Python code from markdown block. ---")
        log("--- DEBUG: Extracted code length: " + str(len(code)) + " characters ---")

    if "from manim import *" not in code:
        code = "from manim import *\n\n" + code
        log("--- DEBUG: Added missing 'from manim import *' import. ---")

    log("--- DEBUG: Final sanitized code length: " + str(len(code)) + " characters ---")
    log("--- DEBUG: Final code: " + repr(code) + " ---")
    return code


def generate_manim_code(llm, description):
    """Generates the initial Manim code for a single scene."""
    template = read_prompt_template("generate_code.txt")
    prompt = template.format(description=description)

    log("--- PROMPT FOR MANIM CODE ---")
    log(prompt)
    response = llm.invoke([HumanMessage(content=prompt)])
    code = response.content.strip()
    log("--- AI RESPONSE (RAW CODE) ---")
    log(code)
    return sanitize_code(code)


def correct_manim_code(llm, code, error):
    """Corrects the Manim code based on an error message."""
    template = read_prompt_template("correct_code.txt")
    prompt = template.format(code=code, error=error)

    log("--- PROMPT FOR CODE CORRECTION ---")
    log(prompt)
    response = llm.invoke([HumanMessage(content=prompt)])
    new_code = response.content.strip()
    log("--- AI RESPONSE (RAW CORRECTED CODE) ---")
    log(new_code)
    return sanitize_code(new_code)


def render_manim_code(code, output_dir, file_name):
    """
    Renders a single Manim scene and returns the full path to the complete video file,
    ignoring the partial movie files.
    """
    class_name = "Scene"
    for line in code.split("\n"):
        if line.strip().startswith("class ") and "Scene" in line:
            class_name = line.split("class ")[1].split("(")[0].strip()
            break
    log("--- DEBUG: Detected scene class name: " + class_name + " ---")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as temp_file:
        temp_file.write(code)
        temp_file_path = temp_file.name

    try:
        cmd = [
            sys.executable,
            "-m",
            "manim",
            temp_file_path,
            class_name,
            "-o",
            file_name,
            "--media_dir",
            output_dir,
            "-v",
            "WARNING",
            "-qh",
            "--resolution",
            "1920,1080",
        ]
        log("--- DEBUG: Executing Manim command: " + " ".join(cmd) + " ---")
        process = subprocess.run(
            cmd, capture_output=True, text=True, check=False, encoding="utf-8"
        )

        if process.returncode != 0:
            # Enhanced error formatting for better AI feedback
            stdout_clean = process.stdout.strip() if process.stdout else "No stdout output"
            stderr_clean = process.stderr.strip() if process.stderr else "No stderr output"

            # Extract key error information for AI understanding
            error_analysis = []
            if "FileNotFoundError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Missing file - You referenced a file that doesn't exist")
            if "SyntaxError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Python syntax error - Check your code syntax")
            if "AttributeError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Attribute error - You used an invalid method or property")
            if "ImportError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Import error - Missing or incorrect imports")
            if "ValueError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Value error - Check your parameter values")
            if "TypeError" in stderr_clean:
                error_analysis.append("ERROR TYPE: Type error - Check data types and method calls")

            error_parts = [
                "=== RENDER FAILED ===\n",
                "RETURN CODE: " + str(process.returncode) + "\n\n",
                "ERROR ANALYSIS:\n" + "\n".join(error_analysis) + "\n\n" if error_analysis else "",
                "--- MANIM STDOUT ---\n",
                stdout_clean,
                "\n\n--- MANIM STDERR ---\n",
                stderr_clean,
                "\n\n=== FIX INSTRUCTIONS ===\n",
                "1. Read the error message carefully\n",
                "2. Identify the specific line causing the problem\n",
                "3. Fix ONLY the broken part - don't rewrite working code\n",
                "4. Ensure ALL elements use Manim primitives only\n",
                "5. Keep elements within frame boundaries [-7,7] x [-4,4]\n"
            ]
            error_message = "".join(error_parts)
            return None, error_message

        for root, dirs, files in os.walk(output_dir):
            if file_name in files and "partial_movie_files" not in root:
                found_path = os.path.join(root, file_name)
                log("--- DEBUG: Found final rendered video at: " + found_path + " ---")
                return found_path, None

        return (
            None,
            "--- AGENT ERROR: Could not find the rendered video file after a successful render. ---",
        )

    finally:
        os.unlink(temp_file_path)


def main():
    try:
        if len(sys.argv) != 5:
            log("--- FATAL ERROR: Agent requires 4 arguments. ---")
            print(
                "FINAL_RESULT: "
                + json.dumps({"success": False, "error": "Invalid arguments"})
            )
            return

        concept_name, concept_description, output_dir, api_key = (
            sys.argv[1],
            sys.argv[2],
            sys.argv[3],
            sys.argv[4],
        )

        llm = initialize_llm(api_key)

        scenes = get_video_scenes(llm, concept_name, concept_description)
        successful_clips = 0

        for i, scene_description in enumerate(scenes):
            log(
                "--- Generating Clip "
                + str(i + 1)
                + "/"
                + str(len(scenes))
                + ": "
                + scene_description
                + " ---"
            )
            output_filename = "clip_" + str(i) + ".mp4"

            code = None
            error = "Initial code generation failed."

            for attempt in range(1, 4):
                log("--- Clip " + str(i + 1) + ", Attempt " + str(attempt) + " ---")
                if code is None:
                    code = generate_manim_code(llm, scene_description)
                else:
                    code = correct_manim_code(llm, code, error)

                video_path, error = render_manim_code(code, output_dir, output_filename)

                if error is None:
                    log("--- Clip " + str(i + 1) + " rendered successfully. ---")
                    print("CLIP_SUCCESS: " + video_path, flush=True)
                    successful_clips += 1
                    break

                log(
                    "--- Clip "
                    + str(i + 1)
                    + ", Attempt "
                    + str(attempt)
                    + " failed. ---"
                )

            if error is not None:
                log(
                    "--- FAILED to generate clip "
                    + str(i + 1)
                    + " after 3 attempts. Skipping this clip. ---"
                )

        if successful_clips == 0:
            log("--- All clips failed to generate. Aborting video generation. ---")
            print(
                "FINAL_RESULT: "
                + json.dumps({"success": False, "error": "All clips failed to render."})
            )
        else:
            log("--- Agent finished generating clips. ---")
            print("FINAL_RESULT: " + json.dumps({"success": True}))

    except Exception as e:
        log("--- FATAL CRASH in agent's main loop: " + str(e) + " ---")
        print(
            "FINAL_RESULT: "
            + json.dumps({"success": False, "error": "Agent crashed unexpectedly"})
        )


if __name__ == "__main__":
    main()
