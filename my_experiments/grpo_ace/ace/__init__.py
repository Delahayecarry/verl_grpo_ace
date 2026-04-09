"""
ACE模块：基于真实ACE项目架构的IFC数字交付领域适配。
三角色架构：Generator, Reflector, Curator
Playbook格式：[id] helpful=X harmful=Y :: content
"""

from .playbook import Playbook, PlaybookStore, parse_playbook_line, format_playbook_line
from .retriever import PlaybookRetriever, RetrieverConfig
from .prompt_builder import build_prompt_bundle, build_system_prompt, build_user_message
from .reflector import Reflector
from .curator import Curator
