import json

def generate_qa_pairs(bible_json_path, output_path, group_size=5):
    with open(bible_json_path, 'r', encoding='utf-8') as f:
        bible_data = json.load(f)

    qa_pairs = []

    for book in bible_data['books']:
        book_name = book['name']
        for chapter in book['chapters']:
            chapter_num = chapter['chapter']
            verses = chapter['verses']

            # Group verses into passages of group_size
            for i in range(0, len(verses), group_size):
                passage_verses = verses[i:i+group_size]

                # Build passage text
                passage_text = ""
                for v in passage_verses:
                    passage_text += f"{book_name} {chapter_num}:{v['verse']} {v['text']}\n"

                # Create one QA pair for each verse in the group
                for v in passage_verses:
                    question = f"What does {book_name} {chapter_num}:{v['verse']} say?"
                    answer = v['text']

                    prompt = f"Passages:\n{passage_text}\nQuestion: {question}\nAnswer:"

                    qa_pairs.append({
                        "prompt": prompt,
                        "completion": answer
                    })

    # Write to JSONL file
    with open(output_path, 'w', encoding='utf-8') as fout:
        for pair in qa_pairs:
            json.dump(pair, fout, ensure_ascii=False)
            fout.write("\n")

    print(f"Generated {len(qa_pairs)} QA pairs in '{output_path}'.")


# Usage example:
generate_qa_pairs('kjv.json', 'bible_qa_finetune.jsonl', group_size=5)
