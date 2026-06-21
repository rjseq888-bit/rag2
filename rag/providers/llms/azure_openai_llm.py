from typing import AsyncGenerator
from openai import AsyncAzureOpenAI
from rag.core.interfaces import ILLMProvider

class AzureOpenAILLM(ILLMProvider):
    def __init__(self, api_key: str, azure_endpoint: str, api_version: str = "2024-02-01", azure_deployment: str = "gpt-4", temperature: float = 0.0):
        self.client = AsyncAzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint
        )
        self.azure_deployment = azure_deployment
        self.temperature = temperature

    async def generate(self, prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await self.client.chat.completions.create(
            model=self.azure_deployment,
            messages=messages,
            temperature=self.temperature
        )
        return response.choices[0].message.content

    async def generate_stream(self, prompt: str, system_prompt: str = "") -> AsyncGenerator[str, None]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = await self.client.chat.completions.create(
            model=self.azure_deployment,
            messages=messages,
            temperature=self.temperature,
            stream=True
        )
        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
