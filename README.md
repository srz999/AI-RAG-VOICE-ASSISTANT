# RAG AI Voice Assistant

![Block Diagram](image.png)

## Overview

The RAG AI Voice Assistant is a comprehensive system designed to interact with users through spoken commands and questions. It leverages various components to provide a seamless user experience:

- **User**: Interacts with the voice assistant by providing spoken instructions or questions.
- **Voice to Text Conversion**: Converts the user's speech into text for computer processing.
- **Faster Whisper Model**: Recognizes speech using the Faster Whisper model.
- **OLLAMA & MISTRAL**: Large language models (LLMs) used for processing user queries and generating responses.
- **RAG Retrieval Augmented Generation**: Combines information from conversation history and the internet to generate responses.
- **Chat Memory**: Stores past conversations with the user.
- **Text to Voice Conversion**: Converts generated text responses back into speech.
- **Voice Assistant Bot**: Integrates all components to enable voice-based interaction.
