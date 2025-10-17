"""
LLM-based rescoring for N-best hypotheses from CTC decoder.
Competition-winning strategy: use language model to rerank decoded sequences.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple
import heapq


class CTCBeamSearch:
    """
    Beam search decoder for CTC outputs.
    Generates N-best hypotheses instead of single greedy decode.
    """
    def __init__(self, beam_width=10, blank_id=0):
        """
        Args:
            beam_width: Number of hypotheses to maintain
            blank_id: CTC blank token ID
        """
        self.beam_width = beam_width
        self.blank_id = blank_id
    
    def decode(self, logits):
        """
        Perform beam search decoding on CTC logits.
        
        Args:
            logits: (T, V) log probabilities for single sequence
        
        Returns:
            List of (sequence, score) tuples, sorted by score (best first)
        """
        T, V = logits.shape
        log_probs = torch.log_softmax(logits, dim=-1)
        
        # Initialize beam with empty sequence
        # Beam entry: (prefix, last_char, score)
        beam = [('', self.blank_id, 0.0)]
        
        for t in range(T):
            candidates = []
            
            for prefix, last_char, score in beam:
                # Extend with blank
                blank_score = score + log_probs[t, self.blank_id].item()
                candidates.append((prefix, self.blank_id, blank_score))
                
                # Extend with all non-blank tokens
                for c in range(V):
                    if c == self.blank_id:
                        continue
                    
                    new_score = score + log_probs[t, c].item()
                    
                    # CTC rules: can't repeat same character unless blank in between
                    if c == last_char:
                        # Repeated character: only allowed after blank
                        if last_char == self.blank_id:
                            new_prefix = prefix + str(c)
                            candidates.append((new_prefix, c, new_score))
                    else:
                        # Different character: always allowed
                        new_prefix = prefix + str(c) if last_char != self.blank_id else prefix + str(c)
                        candidates.append((new_prefix, c, new_score))
            
            # Keep top beam_width candidates
            candidates.sort(key=lambda x: x[2], reverse=True)
            beam = candidates[:self.beam_width]
        
        # Convert prefix strings to ID lists
        results = []
        for prefix, _, score in beam:
            if prefix:
                ids = [int(c) for c in prefix.split() if c.isdigit()] if ' ' in prefix else [int(c) for c in prefix if c.isdigit()]
                results.append((ids, score))
            else:
                results.append(([], score))
        
        return results
    
    def decode_batch(self, logits_batch):
        """
        Batch beam search decoding.
        
        Args:
            logits_batch: (B, T, V) log probabilities
        
        Returns:
            List of B lists, each containing N-best (sequence, score) tuples
        """
        batch_results = []
        for b in range(logits_batch.size(0)):
            logits = logits_batch[b]  # (T, V)
            results = self.decode(logits)
            batch_results.append(results)
        return batch_results


class PhonemeToWordConverter:
    """
    Converts phoneme sequences to word sequences using pronunciation dictionary.
    """
    def __init__(self, pronunciation_dict=None):
        """
        Args:
            pronunciation_dict: Dict mapping phoneme sequences to words
                                e.g., "k ae t" -> "cat"
        """
        self.pronunciation_dict = pronunciation_dict or self._create_simple_dict()
    
    def _create_simple_dict(self):
        """
        Create a simple pronunciation dictionary (placeholder).
        In practice, use CMUDict or similar resource.
        """
        return {
            '19 26': 'the',    # Example: phoneme IDs for "THE"
            '19 26 1': 'cat',  # Example
            # Add more mappings from actual phoneme inventory
        }
    
    def phonemes_to_words(self, phoneme_ids):
        """
        Convert phoneme ID sequence to word sequence.
        
        Args:
            phoneme_ids: List of phoneme IDs
        
        Returns:
            String of words
        """
        # Simple approach: lookup entire sequence
        phoneme_str = ' '.join(map(str, phoneme_ids))
        
        if phoneme_str in self.pronunciation_dict:
            return self.pronunciation_dict[phoneme_str]
        
        # Fallback: try greedy segmentation
        words = []
        current = []
        
        for pid in phoneme_ids:
            current.append(pid)
            current_str = ' '.join(map(str, current))
            
            if current_str in self.pronunciation_dict:
                words.append(self.pronunciation_dict[current_str])
                current = []
        
        # Handle remaining phonemes
        if current:
            words.append('UNK')
        
        return ' '.join(words) if words else 'UNK'


class LLMRescorer:
    """
    Uses a language model to rescore N-best hypotheses.
    """
    def __init__(self, model_name='gpt2', device='cuda'):
        """
        Args:
            model_name: Hugging Face model name (e.g., 'gpt2', 'gpt2-medium')
            device: Device for LLM inference
        """
        self.device = device
        self.model_name = model_name
        
        try:
            from transformers import GPT2LMHeadModel, GPT2Tokenizer
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
            self.model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
            self.model.eval()
            print(f"Loaded LLM: {model_name}")
        except ImportError:
            print("Warning: transformers not installed. Install with: pip install transformers")
            self.model = None
            self.tokenizer = None
    
    def compute_perplexity(self, text):
        """
        Compute perplexity of text using language model.
        Lower perplexity = more likely according to LM.
        
        Args:
            text: String of words
        
        Returns:
            Perplexity score (float)
        """
        if self.model is None or self.tokenizer is None:
            return 1.0  # Fallback
        
        # Tokenize
        inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss.item()
        
        # Perplexity = exp(loss)
        perplexity = np.exp(loss)
        return perplexity
    
    def rescore_hypotheses(self, hypotheses, ctc_scores, alpha=0.5):
        """
        Rescore N-best hypotheses using LLM.
        
        Args:
            hypotheses: List of hypothesis strings
            ctc_scores: List of CTC scores for each hypothesis
            alpha: Weight for LLM score vs CTC score (0=only CTC, 1=only LLM)
        
        Returns:
            List of (hypothesis, combined_score) tuples, sorted by score
        """
        rescored = []
        
        for hyp, ctc_score in zip(hypotheses, ctc_scores):
            # Compute LM score (negative perplexity for higher=better)
            perplexity = self.compute_perplexity(hyp)
            lm_score = -perplexity  # Lower perplexity = higher score
            
            # Combine scores
            combined_score = (1 - alpha) * ctc_score + alpha * lm_score
            rescored.append((hyp, combined_score))
        
        # Sort by combined score (descending)
        rescored.sort(key=lambda x: x[1], reverse=True)
        
        return rescored


class NBestRescoring:
    """
    End-to-end N-best hypothesis generation and LLM rescoring pipeline.
    """
    def __init__(self, beam_width=10, llm_model='gpt2', device='cuda', alpha=0.3):
        """
        Args:
            beam_width: Beam search width
            llm_model: LLM model name
            device: Device for computation
            alpha: LLM vs CTC score weight
        """
        self.beam_search = CTCBeamSearch(beam_width=beam_width)
        self.phoneme_converter = PhonemeToWordConverter()
        self.llm_rescorer = LLMRescorer(model_name=llm_model, device=device)
        self.alpha = alpha
    
    def decode_and_rescore(self, logits):
        """
        Full pipeline: CTC beam search → phoneme-to-word → LLM rescore.
        
        Args:
            logits: (T, V) CTC logits for single sequence
        
        Returns:
            best_hypothesis: String (best according to LLM)
            all_hypotheses: List of (hypothesis, score) tuples
        """
        # 1. Beam search to get N-best phoneme sequences
        nbest_phonemes = self.beam_search.decode(logits)
        
        # 2. Convert phonemes to words
        nbest_words = []
        ctc_scores = []
        
        for phoneme_ids, score in nbest_phonemes:
            words = self.phoneme_converter.phonemes_to_words(phoneme_ids)
            nbest_words.append(words)
            ctc_scores.append(score)
        
        # 3. LLM rescoring
        rescored = self.llm_rescorer.rescore_hypotheses(nbest_words, ctc_scores, alpha=self.alpha)
        
        # 4. Return best hypothesis
        best_hypothesis = rescored[0][0] if rescored else "UNK"
        
        return best_hypothesis, rescored
    
    def decode_batch_and_rescore(self, logits_batch):
        """
        Batch processing version.
        
        Args:
            logits_batch: (B, T, V) CTC logits
        
        Returns:
            best_hypotheses: List of B strings
            all_hypotheses: List of B lists of (hypothesis, score) tuples
        """
        best_hypotheses = []
        all_hypotheses = []
        
        for b in range(logits_batch.size(0)):
            best_hyp, all_hyp = self.decode_and_rescore(logits_batch[b])
            best_hypotheses.append(best_hyp)
            all_hypotheses.append(all_hyp)
        
        return best_hypotheses, all_hypotheses


def finetune_llm_on_domain_text(text_corpus, model_name='gpt2', output_dir='trained_models/llm',
                                  epochs=3, batch_size=8, learning_rate=5e-5):
    """
    Fine-tune LLM on domain-specific text corpus.
    This improves rescoring for brain2text competition.
    
    Args:
        text_corpus: List of text strings (sentences from competition)
        model_name: Base model to fine-tune
        output_dir: Where to save fine-tuned model
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
    
    Returns:
        Path to fine-tuned model
    """
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments
        from torch.utils.data import Dataset
        
        # Load model and tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        
        # Add padding token
        tokenizer.pad_token = tokenizer.eos_token
        
        # Create dataset
        class TextDataset(Dataset):
            def __init__(self, texts, tokenizer, max_length=128):
                self.encodings = tokenizer(texts, truncation=True, padding='max_length', 
                                           max_length=max_length, return_tensors='pt')
            
            def __len__(self):
                return len(self.encodings['input_ids'])
            
            def __getitem__(self, idx):
                return {key: val[idx] for key, val in self.encodings.items()}
        
        dataset = TextDataset(text_corpus, tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            overwrite_output_dir=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            save_steps=10_000,
            save_total_limit=2,
            learning_rate=learning_rate,
            logging_steps=100,
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
        )
        
        # Train
        print(f"Fine-tuning {model_name} on {len(text_corpus)} texts...")
        trainer.train()
        
        # Save
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        print(f"Fine-tuned model saved to {output_dir}")
        return output_dir
        
    except ImportError:
        print("Error: transformers library not installed")
        print("Install with: pip install transformers")
        return None

