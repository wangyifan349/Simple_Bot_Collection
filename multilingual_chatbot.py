"""
pip install jieba scikit-learn kiwipiepy
pip install "fugashi[unidic-lite]"
This project is a simple multilingual chatbot that matches user commands and runs the corresponding functions.
"""


import re

import jieba
from fugashi import Tagger
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# ============================================================
# Language tokenizers
# ============================================================

japanese_tokenizer = Tagger()
korean_tokenizer = Kiwi()


def tokenize(text):
    """
    Select a tokenizer according to the detected writing system.
    """
    # Korean Hangul
    if re.search(r"[\uac00-\ud7a3]", text):
        return [
            token.form
            for token in korean_tokenizer.tokenize(text)
        ]

    # Japanese Hiragana or Katakana
    if re.search(r"[\u3040-\u30ff]", text):
        return [
            word.surface
            for word in japanese_tokenizer(text)
        ]

    # Chinese and other text
    return jieba.lcut(text)


# ============================================================
# Business functions
# ============================================================

def start_music_program():
    return "The music program has started."


def start_weather_program():
    return "The weather program has started."


def stop_music_program():
    return "The music program has stopped."


def get_system_status():
    return "The system is running normally."


# ============================================================
# Command registry
# ============================================================

COMMANDS = {
    # English commands
    "start music program": start_music_program,
    "open music program": start_music_program,
    "run music program": start_music_program,

    "start weather program": start_weather_program,
    "open weather program": start_weather_program,
    "run weather program": start_weather_program,

    "stop music program": stop_music_program,
    "close music program": stop_music_program,

    "check system status": get_system_status,
    "show system status": get_system_status,

    # Chinese commands
    "启动音乐程序": start_music_program,
    "打开音乐程序": start_music_program,
    "运行音乐程序": start_music_program,

    "启动天气程序": start_weather_program,
    "打开天气程序": start_weather_program,
    "运行天气程序": start_weather_program,

    "关闭音乐程序": stop_music_program,
    "停止音乐程序": stop_music_program,

    "查询系统状态": get_system_status,
    "查看系统状态": get_system_status,

    # Japanese commands
    "音楽プログラムを起動": start_music_program,
    "音楽プログラムを開く": start_music_program,
    "音楽プログラムを停止": stop_music_program,

    "天気プログラムを起動": start_weather_program,
    "天気プログラムを開く": start_weather_program,

    "システム状態を確認": get_system_status,

    # Korean commands
    "음악 프로그램 시작": start_music_program,
    "음악 프로그램 열기": start_music_program,
    "음악 프로그램 종료": stop_music_program,

    "날씨 프로그램 시작": start_weather_program,
    "날씨 프로그램 열기": start_weather_program,

    "시스템 상태 확인": get_system_status,
}


# ============================================================
# Text normalization
# ============================================================

def normalize(text):
    """
    Convert text to lowercase and remove punctuation.
    Whitespace is preserved for language tokenization.
    """
    return re.sub(
        r"[^\w\s]+",
        "",
        text.lower(),
    )


# ============================================================
# TF cosine similarity
# ============================================================

def tf_similarity(text_a, text_b):
    """
    Calculate TF cosine similarity using language-specific
    tokenization and scikit-learn.
    """
    if not text_a or not text_b:
        return 0.0

    vectorizer = CountVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=True,
    )

    matrix = vectorizer.fit_transform([
        text_a,
        text_b,
    ])

    return cosine_similarity(
        matrix[0:1],
        matrix[1:2],
    )[0][0]


# ============================================================
# Longest Common Subsequence similarity
# ============================================================

def lcs_similarity(text_a, text_b):
    """
    Calculate case-insensitive LCS similarity.
    """
    text_a = normalize(text_a)
    text_b = normalize(text_b)

    text_a = re.sub(r"\s+", "", text_a)
    text_b = re.sub(r"\s+", "", text_b)

    if not text_a or not text_b:
        return 0.0

    previous_row = [0] * (len(text_b) + 1)

    for char_a in text_a:
        current_row = [0]

        for index, char_b in enumerate(text_b, start=1):
            if char_a == char_b:
                current_row.append(
                    previous_row[index - 1] + 1
                )
            else:
                current_row.append(
                    max(
                        previous_row[index],
                        current_row[-1],
                    )
                )

        previous_row = current_row

    return previous_row[-1] / max(
        len(text_a),
        len(text_b),
    )


# ============================================================
# Combined similarity
# ============================================================

def combined_similarity(text_a, text_b):
    """
    Combine TF similarity and LCS similarity.

    TF weight: 50%
    LCS weight: 50%
    """
    normalized_a = normalize(text_a)
    normalized_b = normalize(text_b)

    tf_score = tf_similarity(
        normalized_a,
        normalized_b,
    )

    lcs_score = lcs_similarity(
        normalized_a,
        normalized_b,
    )

    return (
        tf_score * 0.5
        + lcs_score * 0.5
    )


# ============================================================
# Chatbot
# ============================================================

def chatbot(message, threshold=0.45):
    """
    Find the best matching command and execute its function.
    """
    best_command = None
    best_function = None
    best_score = 0.0

    for command, function in COMMANDS.items():
        score = combined_similarity(
            message,
            command,
        )

        if score > best_score:
            best_command = command
            best_function = function
            best_score = score

    if best_score < threshold:
        return "I could not understand that command."

    return (
        f"Matched command: {best_command}\n"
        f"Similarity score: {best_score:.3f}\n"
        f"Execution result: {best_function()}"
    )


# ============================================================
# Run the chatbot
# ============================================================

if __name__ == "__main__":
    print("The chatbot has started.")
    print("Press Ctrl+C to stop the program.")
    while True:
        message = input("User: ").strip()
        print(f"Chatbot:\n{chatbot(message)}")
        print("-" * 50)
