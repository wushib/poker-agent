import torch
import transformers


MODEL_DIR = "./WikiLLM/Weight"
PROMPTS = ["人工智能", "牛顿", "西湖", "亚洲历史"]
GENERATION_KWARGS = {
    "max_new_tokens": 512,
    "do_sample": True,
    "temperature": 0.8,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "no_repeat_ngram_size": 3,
}


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )
    pipe = transformers.pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
    )

    for prompt in PROMPTS:
        result = pipe(
            prompt,
            num_return_sequences=1,
            **GENERATION_KWARGS,
        )[0]["generated_text"]
        print(result)


if __name__ == "__main__":
    main()
