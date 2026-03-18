import json

class Tokenizer:
    def __init__(self, merges_path = "model/merges.txt", vocab_path= "model/vocab.json"):
        self.merges_path = merges_path
        self.vocab_path = vocab_path
        with open(merges_path, 'r', encoding='utf-8') as f:
            self.merge_rules = f.readlines()[1:]
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        self.vocab_rev = {v: k for k, v in self.vocab.items()}

    def splitText(self, text):
        # Split on spaces
        words = text.split(" ")
        tokens = [words[0]] + ["Ġ" + w for w in words[1:]]
        return tokens

    def mergeTokens(self,tokens):
        mergedTokens = []
        for word in tokens:
            # Split word into characters
            chars = list(word)
            #print(chars)
            # We now go through every rule in merges.txt (skip 1st line)
            while True:
                highest_score = len(self.merge_rules)+1
                for rule_i, rule in enumerate(self.merge_rules):
                    r1, r2 = rule.strip("\n").split(" ")
                    #print("Rule:", r1, r2)
                    # We need to iterate through the characters of the word. Look at character i and i+1
                    for i in range(len(chars)-1):
                        c1 = chars[i]
                        c2 = chars[i+1]
                        #print("Checking: ", c1, c2)
                        # If rule matches
                        if r1 == c1 and r2 == c2:
                            if rule_i < highest_score:
                                #print("Rule scored highest: ", r1, r2)
                                highest_score = rule_i
                    
                    #print("Pass complete, moving to next rule:")
                #print("All rules scanned, checking which rule ranked highest")
                # No rules applied
                if highest_score == len(self.merge_rules)+1:
                    mergedTokens.extend(chars)
                    #print("No rule applies, done with word. Result:", chars)
                    break

                for i in range(len(chars)-1):
                    #print(highest_score)
                    r1, r2 = self.merge_rules[highest_score].strip("\n").split(" ")
                    c1 = chars[i]
                    c2 = chars[i+1]
                    #print("Applying rule:",r1,r2)
                    if c1 == r1 and c2 == r2:
                        chars = chars[:i] + [c1+c2] + chars[i+2:]
                        break
        return mergedTokens

    def ttoi(self, token):
        
        return self.vocab[token]
    
    def tstoi(self, tokens):
        return [self.ttoi(x) for x in tokens]

    def tokenize(self, text):
        # Takes in a sentence and outputs a list of integer tokens
        return self.tstoi(self.mergeTokens(self.splitText(text.replace("\n", "Ċ"))))

    def untokenize(self, tid):
        word = self.vocab_rev[tid].replace("Ġ", " ").replace("Ċ", "\n")
        return word
    
if __name__ == "__main__":
    test_text = "The quick brown fox jumped over the lazy dog"
    merges_path = "model/merges.txt"
    vocab_path = "model/vocab.json"
    tokenizer = Tokenizer(merges_path, vocab_path)

    tokens = tokenizer.splitText(test_text)
    mergedTokens = tokenizer.mergeTokens(tokens)
    print(tokenizer.tstoi(mergedTokens))
    print(tokenizer.tokenize(test_text))
    print([tokenizer.untokenize(t) for t in tokenizer.tokenize(test_text)])

    test = "Hello world, how are you?"
    ids = tokenizer.tokenize(test)
    words = [tokenizer.untokenize(t) for t in ids]
    print(ids)
    print(words)
    print("".join(words))