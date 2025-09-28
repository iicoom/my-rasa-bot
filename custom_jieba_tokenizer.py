# custom_jieba_tokenizer.py
from __future__ import annotations
from typing import Any, Text, Dict, List, Optional
import jieba
from jieba import posseg as pseg
from rasa.nlu.tokenizers.tokenizer import Token, Tokenizer
from rasa.shared.nlu.training_data.message import Message

class JiebaTokenizer(Tokenizer):
    """使用 jieba 进行中文分词的自定义分词器"""

    # 提供的功能
    provides = ["tokens"]

    # 默认配置
    defaults = {
        "dictionary_path": None,
        "intent_tokenization_flag": False,
        "intent_split_symbol": "_"
    }

    def __init__(self, component_config: Optional[Dict[Text, Any]] = None) -> None:
        """初始化分词器"""
        # 合并默认配置和用户配置
        config = self.defaults.copy()
        if component_config:
            config.update(component_config)
        
        super().__init__(config)
        
        # 从配置中获取自定义词典路径
        dictionary_path = config.get("dictionary_path")
        if dictionary_path is not None:
            # 加载用户自定义词典
            jieba.load_userdict(dictionary_path)

    def tokenize(self, message: Message, attribute: Text) -> List[Token]:
        """对消息进行分词的核心方法"""
        text = message.get(attribute)
        # 使用 jieba 进行分词和词性标注
        tokenized = pseg.cut(text)
        tokens = []
        start = 0
        for word, flag in tokenized:
            # 计算每个词在原文中的起始和结束位置
            end = start + len(word)
            tokens.append(Token(word, start, end))
            start = end
        return tokens