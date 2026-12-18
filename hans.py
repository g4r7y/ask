#!/usr/bin/env python3
import threading
import inspect
import os
import re
import shutil
import sys
import requests
import json
import argparse
import asyncio
import mdv
import mdv.markdownviewer as mdv_module
from pygments import highlight
from pygments.formatters import Terminal256Formatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound
from contextlib import asynccontextmanager
from prompt_toolkit import PromptSession, ANSI
from prompt_toolkit.patch_stdout import patch_stdout
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.types import Tool, Root, ListRootsResult
from pathlib import Path
from requests.models import HTTPError

# default for all models, unless over-ridden in providers.json
DEFAULT_MAX_TOKENS = 2048

# when size of conversation exceeds this threshold the conversation will be compacted to reduce token usage
AUTO_COMPACT_THRESHOLD = 25

# The system prompt asks for this stop character at the end of each answer, so we can detect truncation.
# Only needed for llama models, this behaviour needs to be enabled for the model by setting "stopChar":true in providers.json
STOP_CHAR = '⏎'

WHITE     = '\033[37m'
BR_WHITE  = '\033[97m'
GREEN     = '\033[32m'
BR_GREEN  = '\033[92m'
YELLOW    = '\033[33m'
BR_YELLOW = '\033[93m'
CYAN      = '\033[36m'
BR_CYAN   = '\033[96m'
RED       = '\033[31m'
DK_GREY   = '\033[90m'
COL_END   = '\033[0m'


# MCP server config, read from mcp.json file at startup
mcp_server_config: dict = {}

# tools fetched from MCP servers at startup: a flat list of (server_name, tool) tuples
mcp_tools: list[tuple[str, Tool]] = []

_mcp_tools_lock = threading.Lock()

# providers config, read from providers.json at startup and on /model command
# provider name -> provider config
providers_config: dict[str, dict] = {}

# default model, as defined in providers config
default_model_ref: str | None = None
# model to use for compaction, as defined in providers config
compaction_model_ref: str | None = None

# the current working directory, changed with the /cd command. MCP tool calls are constrained to it.
working_dir: str = os.path.realpath(os.getcwd())

CWD_PLACEHOLDER = '${cwd}'
ENV_PLACEHOLDER = re.compile(r'\$\{(\w+)\}')


# ---------- Model providers --------------------------------------------------------


def _validate_providers_config(config) -> str | None:
  """Check the structure of a providers.json config. Returns an error message, or None if valid."""
  if not isinstance(config, dict):
    return 'top level must be an object'
  for key in ('defaultModel', 'compactionModel'):
    if key in config and not (isinstance(config[key], str) and config[key]):
      return f"'{key}' must be a non-empty string"
  providers = config.get('providers')
  if not isinstance(providers, dict) or not providers:
    return "'providers' must be a non-empty object"
  for pname, provider in providers.items():
    if not pname or '/' in pname:
      return f"invalid provider name '{pname}' (must not be empty or contain '/')"
    if not isinstance(provider, dict):
      return f"provider '{pname}' must be an object"
    if not (isinstance(provider.get('baseUrl'), str) and provider['baseUrl']):
      return f"provider '{pname}': 'baseUrl' must be a non-empty string"
    if 'apiKey' in provider and not (isinstance(provider['apiKey'], str) and provider['apiKey']):
      return f"provider '{pname}': 'apiKey' must be a non-empty string"
    models = provider.get('models')
    if not isinstance(models, list) or not models:
      return f"provider '{pname}': 'models' must be a non-empty list"
    seen = set()
    for model in models:
      if not isinstance(model, dict):
        return f"provider '{pname}': each model must be an object"
      for key in ('name', 'id'):
        if not (isinstance(model.get(key), str) and model[key]):
          return f"provider '{pname}': each model needs a non-empty '{key}'"
      if '/' in model['name']:
        return f"provider '{pname}': model name '{model['name']}' must not contain '/'"
      if model['name'].lower() in seen:
        return f"provider '{pname}': duplicate model name '{model['name']}'"
      seen.add(model['name'].lower())
      for key in ('tools', 'stopChar', 'streamUsage'):
        if key in model and not isinstance(model[key], bool):
          return f"model '{pname}/{model['name']}': '{key}' must be true or false"
      if 'maxTokens' in model and (isinstance(model['maxTokens'], bool) or not isinstance(model['maxTokens'], int) or model['maxTokens'] < 1):
        return f"model '{pname}/{model['name']}': 'maxTokens' must be a positive integer"
      if 'extraParams' in model and not isinstance(model['extraParams'], dict):
        return f"model '{pname}/{model['name']}': 'extraParams' must be an object"
  return None

def find_model(query: str, providers: dict | None = None) -> tuple[tuple[str, dict] | None, str | None]:
  """Look up a model by 'provider/name', or by bare 'name' if it is unique across providers.
  Returns ((provider_name, model), None) or (None, error message).
  """
  providers = providers_config if providers is None else providers
  query = query.strip().lower()
  if '/' in query:
    provider_query, model_query = query.split('/', 1)
  else:
    provider_query, model_query = None, query
    
  # find matches for provider and model
  matches: list[tuple[str, dict]] = []
  for provider_name, provider in providers.items():
    if provider_query is None or provider_name.lower() == provider_query:
        for model in provider['models']:
            if model['name'].lower() == model_query:
                matches.append((provider_name, model))

  if not matches:
    return None, f"Unknown model '{model_query}'."
  if len(matches) > 1:
    options = ', '.join(f'{pname}/{model["name"]}' for pname, model in matches)
    return None, f"Model name '{model_query}' is ambiguous. Use one of: {options}"
  return matches[0], None

def _missing_env_vars(provider: dict) -> list[str]:
  """Returns list of any unset env vars in a provider's config.
  Looks for ${VAR} in the baseUrl or apiKey settings.
  """
  names = ENV_PLACEHOLDER.findall(provider['baseUrl']) + ENV_PLACEHOLDER.findall(provider.get('apiKey') or '')
  return [name for name in dict.fromkeys(names) if not os.environ.get(name)]

def _interpolate_env(value: str) -> str:
  return ENV_PLACEHOLDER.sub(lambda m: os.environ[m.group(1)], value)

def resolve_model(model_query: str) -> tuple[dict | None, str | None]:
  """Looks up a model and resolves it into a dict containing all required model parameters.
  Interpolates any env vars specified in the config.
  Returns (model config, None) if successful or (None, error message) if model could not be fully resolved.
  """
  found, err = find_model(model_query)
  if err:
    return None, err
  pname, model = found
  provider = providers_config[pname]
  missing = _missing_env_vars(provider)
  if missing:
    return None, f"Provider '{pname}' needs env var {', '.join(missing)} to be set."
  base_url = _interpolate_env(provider['baseUrl'])
  return {
    'ref': f'{pname}/{model["name"]}',
    'id': model['id'],
    'url': base_url.rstrip('/') + '/chat/completions',
    'api_key': _interpolate_env(provider['apiKey']) if provider.get('apiKey') else None,
    'tools': model.get('tools', True),
    'stop_char': model.get('stopChar', False),
    'max_tokens': model.get('maxTokens', DEFAULT_MAX_TOKENS),
    'stream_usage': model.get('streamUsage', True),
    'extra_params': dict(model.get('extraParams') or {}),
  }, None

def available_models() -> dict[str, list[str]]:
  """Models grouped by provider, excluding providers whose env vars are not set."""
  return {
    pname: [f'{pname}/{model["name"]}' for model in provider['models']]
    for pname, provider in providers_config.items() if not _missing_env_vars(provider)
  }

def load_providers_config() -> str | None:
  """Read the providers config from json file. Returns an error message on failure, in which case any
  previously loaded config is left unchanged."""
  global providers_config, default_model_ref, compaction_model_ref
  # config path should be in same dir as this script
  path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'providers.json')
  try:
    with open(path, 'r') as f:
      config = json.load(f)
  except FileNotFoundError:
    return f'Providers config file not found: {path}. Copy providers.json.example to providers.json and edit it.'
  except json.JSONDecodeError as err:
    return f'Providers config file {path} does not contain valid JSON: {err}'
  err = _validate_providers_config(config)
  if err:
    return f'Invalid providers config in {path}: {err}'
  for key in ('defaultModel', 'compactionModel'):
    if key in config:
      _, err = find_model(config[key], config['providers'])
      if err:
        return f"Invalid providers config in {path}: '{key}': {err}"
  providers_config = config['providers']
  default_model_ref = config.get('defaultModel')
  compaction_model_ref = config.get('compactionModel')
  return None

def initial_model_ref() -> str:
  """The model to use at startup when none is given: defaultModel, else the first model listed."""
  if default_model_ref:
    return default_model_ref
  provider_name, provider = next(iter(providers_config.items()))
  return f'{provider_name}/{provider["models"][0]["name"]}'


# ---------- MCP tools---------------------------------------------------------

def _resolve_mcp_config(config: dict) -> dict:
  """Return a copy of a mcp server config with the ${cwd} placeholder replaced by the working directory."""
  def sub(value):
    return value.replace(CWD_PLACEHOLDER, working_dir) if isinstance(value, str) else value
  resolved = dict(config)
  for key in ('command', 'cwd', 'url'):
    if key in resolved:
      resolved[key] = sub(resolved[key])
  if 'args' in resolved:
    resolved['args'] = [sub(a) for a in resolved['args']]
  if resolved.get('env'):
    resolved['env'] = {k: sub(v) for k, v in resolved['env'].items()}
  return resolved

async def _list_mcp_roots(context) -> ListRootsResult:
  """For MCP servers that understand roots, tell server that the working dir is the root."""
  return ListRootsResult(roots=[Root(uri=Path(working_dir).as_uri(), name=os.path.basename(working_dir) or working_dir)])


@asynccontextmanager
async def _mcp_session(config: dict):
  config = _resolve_mcp_config(config)
  # determine the type of transport from the server's config
  if config.get('command'):
    transport = 'stdio' 
  elif config.get('url'):
    transport = 'http'
  else:
    transport = None

  # open a connection to the MCP server and yield an initialized session
  if transport == 'stdio':
    params = StdioServerParameters(command=config['command'], args=config.get('args', []), env=config.get('env'), cwd=config.get('cwd'))
    with open(os.devnull, 'w') as devnull:
      async with stdio_client(params, errlog=devnull) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream, list_roots_callback=_list_mcp_roots) as session:
          await session.initialize()
          yield session

  elif transport == 'http':
    async with streamable_http_client(config['url']) as (read_stream, write_stream):
      async with ClientSession(read_stream, write_stream, list_roots_callback=_list_mcp_roots) as session:
        await session.initialize()
        yield session

  else:
    raise ValueError(f"invalid MCP server config")

async def _fetch_mcp_tools(config: dict) -> list:
  async with _mcp_session(config) as session:
    result = await session.list_tools()
    return result.tools

async def _call_mcp_tool(config: dict, tool_function: str, tool_args: dict) -> dict:
  async with _mcp_session(config) as session:
    result = await session.call_tool(tool_function, tool_args)
    if result.structured_content is not None:
      return result.structured_content
    # if no structured content fall back to concatenating any text content blocks
    text = ''.join(block.text for block in result.content if block.type == 'text')
    return { 'result': text }

def _connect_mcp_server(server_name, config):        
    # Show connecting message
    print(f'{DK_GREY}Connecting to MCP server: {server_name}...{COL_END}')
    try:
        tools = asyncio.run(_fetch_mcp_tools(config))
        with _mcp_tools_lock:
            for tool in tools:
                mcp_tools.append((server_name, tool))
        print(f'{DK_GREY}Connected to MCP server: {server_name} \u2714{COL_END}')
    except Exception as err:
        print(f'{RED}Failed to connect to MCP server {server_name}: {err}{COL_END}')


def connect_mcp_servers():
    global mcp_tools
    mcp_tools = []
    if not mcp_server_config:
        return
    threads = []
    for server_name, cfg in mcp_server_config.items():
        t = threading.Thread(target=_connect_mcp_server, args=(server_name, cfg), daemon=True)
        t.start()
        threads.append(t)
    # Do not join; return immediately

def _validate_mpc_server_config(config) -> str | None:
  if not isinstance(config, dict):
    return "entry must be an object"

  has_command = bool(config.get('command'))
  has_url = bool(config.get('url'))

  if not has_command and not has_url:
    return "must have either 'command' (stdio) or 'url' (http)"

  if has_command:
    if not isinstance(config['command'], str):
      return "'command' must be a string"
    if 'args' in config and not isinstance(config['args'], list):
      return "'args' must be a list"
    if 'env' in config and not isinstance(config['env'], dict):
      return "'env' must be an object"
    if 'cwd' in config and not isinstance(config['cwd'], str):
      return "'cwd' must be a string"

  if has_url and not isinstance(config['url'], str):
    return "'url' must be a string"

  return None

def load_mcp_config() -> dict:
  """Read the mcp servers config from json file."""
  global mcp_server_config
  # default to no mcp servers if file not found or other error in config
  mcp_server_config = {}

  # config path should be in same dir as this script
  path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'mcp.json')
  try:
    with open(path, 'r') as f:
      mcp_config = json.load(f)
  except FileNotFoundError:
    pass
  except json.JSONDecodeError:
    print(f'{RED}MCP server config file: {path} does not contain valid JSON. MCP servers will not be used.{COL_END}')
  else:
    servers = mcp_config.get('mcpServers') or {}
    for server_name, server_cfg in servers.items():
      err = _validate_mpc_server_config(server_cfg)
      if err:
        print(f'{RED}Invalid MCP server config for {server_name}: {err}. MCP server will not be used.{COL_END}')
      else:
        mcp_server_config[server_name] = server_cfg

def get_tools() -> list[dict]:
  """Append any tools discovered from the connected MCP server, converted to
  the OpenAI-compatible function-calling schema.
  """
  tools = []
  for server_name, tool in mcp_tools:
    tools.append({
      'type': 'function',
      'function': {
        'name': f'{server_name}__{tool.name}',
        'description': tool.description or '',
        'parameters': tool.input_schema
      }
    })
  return tools


# tool permissions remembered across sessions, keyed by '<server>__<tool>'
allowed_tools: set[str] = set()
denied_tools: set[str] = set()

def _settings_path() -> str:
  # settings file should be in same dir as this script
  return os.path.join(os.path.dirname(os.path.realpath(__file__)), 'settings.json')

def load_permissions():
  """Read tool permissions from the settings file."""
  allowed_tools.clear()
  denied_tools.clear()
  path = _settings_path()
  try:
    with open(path, 'r') as f:
      settings = json.load(f)
    permissions = settings.get('permissions', {})
    if not isinstance(permissions, dict):
      raise ValueError("'permissions' must be an object")
    for key, target in (('allow', allowed_tools), ('deny', denied_tools)):
      names = permissions.get(key, [])
      if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"'permissions.{key}' must be a list of tool names")
      target.update(names)
  except FileNotFoundError:
    pass
  except (json.JSONDecodeError, ValueError, AttributeError) as err:
    allowed_tools.clear()
    denied_tools.clear()
    print(f'{RED}Settings file: {path} is invalid ({err}). Saved tool permissions will not be used.{COL_END}')

def save_permissions():
  """Write tool permissions to the settings file."""
  path = _settings_path()
  tmp_path = f'{path}.tmp'
  try:
    settings = {}
    try:
      with open(path, 'r') as f:
        settings = json.load(f)
    except FileNotFoundError:
      pass
    if not isinstance(settings, dict) or not isinstance(settings.get('permissions', {}), dict):
      raise ValueError('existing file has an unexpected structure, so it was not overwritten')
    settings['permissions'] = { **settings.get('permissions', {}), 'allow': sorted(allowed_tools), 'deny': sorted(denied_tools) }
    with open(tmp_path, 'w') as f:
      json.dump(settings, f, indent=2)
      f.write('\n')
    os.replace(tmp_path, path)
  except (OSError, ValueError) as err:
    print(f'{YELLOW}Could not save tool permissions to {path}: {err}{COL_END}')

PATH_ARG_KEYS = {
  'path', 'paths', 'file', 'files', 'file_path', 'filepath', 'relative_path', 'directory', 'dir', 'folder',
  'cwd', 'root', 'repo_path', 'repository', 'repo', 'source', 'destination', 'target', 'project', 'project_path',
}

def _is_within_working_dir(value: str) -> bool:
  path = os.path.realpath(os.path.join(working_dir, os.path.expanduser(value)))
  return os.path.commonpath([path, working_dir]) == working_dir

def _paths_outside_working_dir(tool_args, key: str = '') -> list[str]:
  """Find any tool arguments that look like paths and resolve outside the working dir."""
  found = []
  if isinstance(tool_args, dict):
    # recursively check all items in dict
    for k, v in tool_args.items():
      found += _paths_outside_working_dir(v, str(k).lower())
  elif isinstance(tool_args, list):
    # recursively check all list items
    for v in tool_args:
      found += _paths_outside_working_dir(v, key)
  elif isinstance(tool_args, str) and tool_args and '://' not in tool_args:
    # got to a string, so check if it is an outside path
    looks_like_path = key in PATH_ARG_KEYS or os.path.isabs(tool_args) or tool_args.startswith('~')
    if looks_like_path and '\n' not in tool_args and not _is_within_working_dir(tool_args):
      found.append(tool_args)
  return found

def approve_tool_call(tool_function: str, tool_args: dict) -> bool:
  """Ask the user to approve a tool call, remembering 'always' answers for the session.
  Calls with paths outside the working directory are always prompted for, and can't be remembered."""
  if tool_function in denied_tools:
    return False
  outside = _paths_outside_working_dir(tool_args)
  if tool_function in allowed_tools and not outside:
    return True
  print(f"{CYAN}Tool call requested: {tool_function.replace('__', ' ')}{COL_END}")
  print(f"{YELLOW}{json.dumps(tool_args, indent=2, ensure_ascii=False)}{COL_END}")
  if outside:
    print(f"{YELLOW}Warning: outside the working directory ({working_dir}): {', '.join(outside)}{COL_END}")
    options = '[y]es / [n]o'
  else:
    options = '[y]es / [n]o / [a]llow always / [d]eny always'
  while True:
    try:
      answer = input(f"{CYAN}Allow? {options}: {COL_END}").strip().lower()
    except (EOFError, KeyboardInterrupt):
      print()
      return False
    if answer in ('y', 'yes'):
      return True
    if answer in ('n', 'no'):
      return False
    if outside:
      continue
    if answer in ('a', 'allow'):
      allowed_tools.add(tool_function)
      denied_tools.discard(tool_function)
      save_permissions()
      return True
    if answer in ('d', 'deny'):
      denied_tools.add(tool_function)
      allowed_tools.discard(tool_function)
      save_permissions()
      return False


def run_tool(tool_function, tool_args) -> dict:
  """Call the tool on the connected MCP server and return its result, if the user approves."""
  if not approve_tool_call(tool_function, tool_args):
    return { 'error': 'The user denied permission to run this tool call.' }
  try:
    server_name, function_name = tool_function.split('__',1)
    return asyncio.run(_call_mcp_tool(mcp_server_config[server_name], function_name, tool_args))
  except Exception as err:
    print(RED + f'Failed to call MCP tool {tool_function}: {err}' + COL_END)
    return { 'error': str(err) }


# ---------- LLM interface ----------------------------------------------------

def as_text(value) -> str | None:
  """Helper to return value as a string.

  Response token may have been co-erced to a non-string when serialised,
  so, if necessary, this reverses that to ensure it is a string.
  """
  if value is None or isinstance(value, str):
    return value
  return json.dumps(value)

def _to_int(value) -> int:
  try:
    return int(value or 0)
  except (TypeError, ValueError):
    return 0

def parse_usage(u: dict | None) -> dict | None:
  """Build a usage object from an OpenAI-compatible response (or None if there isn't one)."""
  if not isinstance(u, dict):
    return None
  prompt = _to_int(u.get('prompt_tokens', u.get('input_tokens')))
  completion = _to_int(u.get('completion_tokens', u.get('output_tokens')))
  prompt_details = u.get('prompt_tokens_details') or u.get('input_tokens_details') or {}
  completion_details = u.get('completion_tokens_details') or u.get('output_tokens_details') or {}

  reasoning = _to_int(
     completion_details.get('reasoning_tokens') or completion_details.get('thinking_tokens')
   )

  return {
    'prompt': prompt,
    'completion': completion,
    'total': _to_int(u.get('total_tokens')) or prompt + completion,
    'cached': _to_int(prompt_details.get('cached_tokens')) if isinstance(prompt_details, dict) else 0,
    'reasoning': reasoning
  }

def raise_for_bad_response(response):
  if not response.ok:
    try:
        # Try to parse JSON error details
        err_info = response.json()
        err_msg = err_info.get('error') or err_info.get('message') or response.text
    except Exception:
        err_msg = response.text
    raise HTTPError(f'{response.status_code}: {err_msg}')

def synchronous_llm_request(creds: dict[str, str], model: str, payload: dict[str, str]):
  """Send a request to cloudflare workers AI and wait for complete reponse (only used for images)."""
  urlTemplate = 'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{cf_model}'
  url = urlTemplate.format(account=creds['account'], cf_model=model)
  hdrs = {'Authorization': 'Bearer '+ creds['token']}

  try:
    response = requests.post(url, headers=hdrs, data=json.dumps(payload))
    raise_for_bad_response(response)
  except Exception as err:
    print(f'{RED}Error: {err}{COL_END}')
    return ''

  result = response.json().get('result')
  if result is None:
    print('Unexpected response from Workers AI:\n', response.json())
    return ''

  answer = as_text(result.get('description'))
  if answer is None:
    print(f'Failed to parse {model} response:', result)
    answer = ''

  return answer

def streaming_llm_request(model: dict, payload: dict, on_text, on_reasoning):
  """Send a request to the model's OpenAI-compatible chat completions endpoint and receive server-sent event (SSE) 
  stream with incremental response. Response deltas are passed to callbacks for rendering as they come in.
  """
  on_text = on_text or (lambda _: None)
  on_reasoning = on_reasoning or (lambda _: None)
  url = model['url']
  hdrs = { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' }
  if model['api_key']:
    hdrs['Authorization'] = 'Bearer ' + model['api_key']
  payload = { **payload, 'model': model['id'], 'stream': True }
  if model.get('stream_usage', True):
    # without this, OpenAI-style servers don't report token usage in the stream
    payload['stream_options'] = { 'include_usage': True }

  answer = ''
  reasoning = ''
  # the key used in the model api for reasoning, use this as default but we'll change it if model uses something different
  reasoning_key = 'reasoning_content'
  finish_reason = None
  # tool call fragments, keyed by their index in the response, accumulated across chunks
  tool_frags: dict[int, dict] = {}
  complete = False
  # providers may repeat running totals, so keep only the last usage object seen
  raw_usage = None

  try:
    with requests.post(url, headers=hdrs, data=json.dumps(payload), stream=True, timeout=(10, 300)) as response:
      raise_for_bad_response(response)
      response.encoding = 'utf-8'
      for line in response.iter_lines(decode_unicode=True):
        # blank lines separate events, and ':' lines are keep-alive comments
        if not line or line.startswith(':') or not line.startswith('data:'):
          continue
        data = line[len('data:'):].strip()
        if data == '[DONE]':
          complete = True
          break
        try:
          chunk = json.loads(data)
        except json.JSONDecodeError:
          print(f'Invalid JSON response: {data}')
          continue

        if chunk.get('usage'):
          raw_usage = chunk['usage']
          
        choices = chunk.get('choices') or []
        if not choices:
          # final usage-only chunk
          continue
        choice = choices[0]
        delta = choice.get('delta') or {}

        text = as_text(delta.get('content')) or ''
        if text:
          answer += text
          on_text(text)

        # some models have 'reasoning', others have 'reasoning_content', claude has 'reasoning_text'
        for key in ('reasoning_content', 'reasoning', 'reasoning_text'):
          thinking = as_text(delta.get(key)) or ''
          if thinking:
            # remember which key this model uses, so we can echo it back when making tool calls
            reasoning_key = key
            reasoning += thinking
            on_reasoning(thinking)
            break

        for tc in delta.get('tool_calls') or []:
          index = tc.get('index')
          if index is None:
            index = max(tool_frags) if tool_frags else 0
          if index not in tool_frags:
            # create new tool frag
            tool_frags[index] = { 'id': None, 'name': None, 'arguments': '' }
          frag = tool_frags[index]  
          # populate tool frag from tool_call chunk                                                                                                                                                             ┃
          if tc.get('id'):
            frag['id'] = tc['id']
          function = tc.get('function') or {}
          if function.get('name'):
            frag['name'] = function['name']
          # arguments arrive as partial JSON string fragments
          frag['arguments'] += function.get('arguments') or ''

        if choice.get('finish_reason'):
          finish_reason = choice['finish_reason']
  except Exception as err:
    print(f'\n{RED}Error: {err}{COL_END}')
    return None

  if not complete:
    # the stream should always end with a [DONE] sentinel, so this means it was cut short
    print(f'\n{RED}Response stream ended unexpectedly.{COL_END}')

  tool_calls = [
    {
      'id': frag['id'] or f'call_{index}',
      'type': 'function',
      'function': { 'name': frag['name'], 'arguments': frag['arguments'] or '{}' }
    }
    for index, frag in sorted(tool_frags.items()) if frag['name']
  ]

  if model['stop_char']:
    # our system prompt asks to append special stop char, so if it's not there then response is (probably) truncated
    truncated = STOP_CHAR not in answer[-10:] and len(answer) > 800
    # strip the stop char from the answer
    answer = answer.rstrip().removesuffix(STOP_CHAR).rstrip()
  else:
    # model should report truncation as either 'model_length' or 'length'
    truncated = finish_reason in ('length', 'model_length')

  return answer, reasoning, reasoning_key, truncated, tool_calls, parse_usage(raw_usage)

def prompt_llm(model: dict, messages: list[dict[str, str]], on_text=None, on_reasoning=None):
  payload = { 
    'messages': messages,
    'max_tokens': model['max_tokens']
  }

  if model['tools']:
    # model supports MCP tool calling
    tools = get_tools()
    if tools:
      payload['tools'] = tools

  # merge any per-model extra parameters (e.g. reasoning_effort) from providers.json
  payload.update(model.get('extra_params') or {})

  # assume all our models support streaming
  result = streaming_llm_request(model, payload, on_text, on_reasoning)
  if result is None:
    return '','','reasoning_content',False,[],None
  return result

def get_summary(current_model: dict, messages: list[dict[str, str]]):
  """Summarise the conversation history, using the configured compaction model (a smaller one), or else the current model."""
  system_message = { 'role': 'system', 'content': 'You are a concise chat bot' }
  user_message = { 'role': 'user', 'content': 'Condense the conversation history into a brief summary (100 words or less) that captures the essential information and context, focussing mainly on details provided by the user' }
  messages = [system_message] + messages + [user_message]
  model = current_model
  if compaction_model_ref:
    compaction_model, err = resolve_model(compaction_model_ref)
    if err:
      print(f'{YELLOW}Compaction model unavailable ({err}) - using {current_model["ref"]}.{COL_END}')
    else:
      model = compaction_model
  answer, *_, usage = prompt_llm(model, messages)
  return answer, usage, model['ref']

# ---------- Markdown handling ------------------------------------------------

def split_table_cells(line: str) -> list[str]:
  """Split a markdown table row into its cells, respecting escaped pipes."""
  line = line.strip()
  cells = re.split(r'(?<!\\)\|', line)
  # the outer pipes produce empty cells at each end, which are not real columns
  if line.startswith('|'):
    cells = cells[1:]
  if line.endswith('|') and len(cells) > 1:
    cells = cells[:-1]
  return [cell.strip().replace('\\|', '|') for cell in cells]


def strip_emphasis(cell: str) -> str:
  """Remove any emphasis markers wrapping a whole cell.
  The first column of a table is often bold, so this needs to be stripped to avoid
  us adding double emphasis later.
  """
  cell = cell.strip()
  for marker in ('***', '**', '*', '__', '_'):
    while len(cell) > 2 * len(marker) and cell.startswith(marker) and cell.endswith(marker):
      cell = cell[len(marker):-len(marker)].strip()
  return cell


def is_table_alignment_row(line: str) -> bool:
  """Check for the |---|:--:| second line of a markdown table."""
  line = line.strip()
  return line.startswith('|') and '-' in line and re.fullmatch(r'[\s|:-]+', line) is not None


def transpose_table(table_lines: list[str], width: int) -> list[str]:
  """Rewrite a markdown table into a transpose form, if it is too wide for the terminal.
  Each row is rewritten into several lines containing that row's content. The first line 
  becomes a heading (the first cell in the row), followed by a labelled list of the remaining
  cells. Tables that already fit the terminal width are returned as is.
  """
  headers = [strip_emphasis(cell) for cell in split_table_cells(table_lines[0])]
  rows = [[strip_emphasis(cell) for cell in split_table_cells(line)] for line in table_lines[2:]]
  if len(headers) < 2 or not rows:
    return table_lines

  # ragged rows are padded so every row lines up with the headers
  rows = [row + [''] * (len(headers) - len(row)) for row in rows]

  # mdv indents by 2 and separates columns by 2, so that is the narrowest it could draw
  columns = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]
  if sum(columns) + 2 * len(headers) <= width:
    return table_lines

  records = []
  for row in rows:
    records.append(f'**{row[0]}**' if row[0] else '**—**')
    records.append('')
    for label, cell in zip(headers[1:], row[1:]):
      if cell:
        records.append(f'- **{label}:** {cell}')
    records.append('')
  return records

def transform_wide_tables(text: str, width: int) -> str:
  """Transform any markdown table that is too wide for the terminal, so that mdv doesn't split the
  table into unreadable rows. Replaces each table row with a transposed equivalent over multiple lines.
  """
  lines = text.split('\n')
  output = []
  in_fence = False
  index = 0
  while index < len(lines):
    line = lines[index]
    if line.lstrip().startswith('```'):
      in_fence = not in_fence
    # a table is a header row followed by an alignment row, then its body
    elif not in_fence and line.strip().startswith('|') \
        and index + 1 < len(lines) and is_table_alignment_row(lines[index + 1]):
      end = index
      while end < len(lines) and lines[end].strip().startswith('|'):
        end += 1
      output.extend(transpose_table(lines[index:end], width))
      index = end
      continue
    output.append(line)
    index += 1
  return '\n'.join(output)

# mdv prefixes code lines with '| ' and uses its own theme colours. Instead, drop the prefix and
# highlight code with a pygments style.
CODE_STYLE = 'monokai'
CODE_FORMATTER = Terminal256Formatter(style=CODE_STYLE)

DIFF_LANGS = {'diff', 'patch', 'udiff'}

def looks_like_diff(raw_code: str) -> bool:
  """Pygments can't guess diffs that lack git/---/+++ headers, so use a simple check."""
  lines = [line for line in raw_code.split('\n') if line.strip()]
  changes = sum(1 for line in lines if line[0] in '+-' and not line.startswith(('---', '+++')))
  return changes > 0 and all(line[0] in '+- @\\' or line.startswith('diff ') for line in lines)

def highlight_code(raw_code: str, lang: str | None = None) -> str:
  lexer = None
  lang = (lang or '').removeprefix('language-').lower()
  if lang in DIFF_LANGS:
    lexer = get_lexer_by_name('diff')
  elif lang:
    try:
      lexer = get_lexer_by_name(lang)
    except ClassNotFound:
      pass
  if lexer is None and looks_like_diff(raw_code):
    lexer = get_lexer_by_name('diff')
  if lexer is None:
    # no guessing: it misfires on command output and other plain text
    lexer = TextLexer()
  return highlight(raw_code, lexer, CODE_FORMATTER).rstrip('\n')

mdv_module.code_pref = ''
mdv_module.style_ansi = highlight_code

# mdv colours **strong**, *emphasis* and `inline code` by changing the text colour. Use ANSI attributes instead:
# bold, italic, and white text on a grey background for inline code.
INLINE_CODE_BG = 238  # 256-colour ANSI code for the inline code background
INLINE_CODE_FG = 231
_mdv_col = mdv_module.col

def _col_with_styles(s, c, bg=0, no_reset=0):
  m = mdv_module
  s = s.replace(m.stng_start, '\033[1m').replace(m.stng_end, '\033[22m')
  s = s.replace(m.emph_start, '\033[3m').replace(m.emph_end, '\033[23m')
  # code ends by restoring the default background and the surrounding text colour
  s = s.replace(m.code_start, f'\033[48;5;{INLINE_CODE_BG}m\033[38;5;{INLINE_CODE_FG}m')
  s = s.replace(m.code_end, f'\033[49m\033[38;5;{c}m')
  return _mdv_col(s, c, bg, no_reset)

mdv_module.col = _col_with_styles

def render_markdown(text: str) -> str:
  """Convert markdown to ANSI."""
  width = shutil.get_terminal_size((80, 24)).columns
  text = transform_wide_tables(text, width)
  return mdv.main(text, cols=width, theme='963.4449') #theme='757.2295'


def split_markdown_blocks(text: str) -> tuple[list[str], str]:
  """Splits off the completed markdown blocks so they can be rendered.

  Returns list of complete blocks, along with the trailing remainder of text that is still in progress.
  A block ends with a blank line, unless it is within fenced code block.
  The last line is never treated as a boundary, as it may be mid-paragraph with more text yet to arrive.
  """
  lines = text.split('\n')
  blocks = []
  current = []
  in_fence = False
  consumed = 0
  for index, line in enumerate(lines):
    closes_fence = False
    if line.lstrip().startswith('```'):
      in_fence = not in_fence
      closes_fence = not in_fence
    current.append(line)
    # if not fenced code block and line is blank or closes a code block, and not last line
    if not in_fence and (closes_fence or line.strip() == '') and index < len(lines) - 1:
      # then this is end of block
      block = '\n'.join(current).strip()
      if block:
        blocks.append(block)
      current = []
      consumed = index + 1
  return blocks, '\n'.join(lines[consumed:])

def has_open_fence(text: str) -> bool:
  return sum(1 for line in text.split('\n') if line.lstrip().startswith('```')) % 2 == 1


class StreamPrinter:
  """Prints text deltas as they arrive. Each time a markdown block is completed its
  raw text is erased and replaced with the rendered version, so the response is
  formatted progressively as it streams in.
  """
  def __init__(self):
    # the raw text currently on screen, below the last rendered output
    self.live = ''
    # answer text that has not been rendered yet
    self.pending = ''
    # set once some text is received
    self.started = False
    # set once some text is rendered
    self.rendered = False
    # set if the live region grows too tall to erase. if set we will only show raw text
    self.raw_only = False
    # set while an unfinished code block is still streaming in. if set we show a placeholder, to be replaced when it fully arrives
    self.held = False

  def _write(self, ansi_text: str, plain_text: str):
    self.live += plain_text
    sys.stdout.write(ansi_text)
    sys.stdout.flush()

  def _erase_live(self) -> bool:
    # erase the raw text written since the last rendered output
    if not self.live:
      return True

    width, height = shutil.get_terminal_size((80, 24))
    # count screen lines, accounting for wrapping of long lines
    lines = sum(max(1, -(-len(line) // width)) for line in self.live.split('\n'))
    if lines >= height:
      # too tall to erase reliably, so leave the raw text in place from here on
      self.raw_only = True
      return False

    sys.stdout.write('\r')
    if lines > 1:
      sys.stdout.write(f'\033[{lines - 1}A')
    sys.stdout.write('\033[J')
    self.live = ''
    return True

  def _commit_live(self):
    # keep what is on screen, but stop treating it as erasable
    if self.live and not self.live.endswith('\n'):
      sys.stdout.write('\n')
    self.live = ''

  def _render(self, blocks: list[str], remainder: str):
    if not blocks or not self._erase_live():
      return
    for block in blocks:
      sys.stdout.write(render_markdown(block).rstrip('\n') + '\n')
    self.rendered = True
    self.held = False
    self.pending = remainder
    # re-print the tail that is not yet a complete block
    self._write(remainder, remainder)

  def _hold(self, blocks: list[str], remainder: str) -> bool:
    # the tail is an unfinished code block: render any completed blocks, then show a placeholder instead of its raw text
    if not self._erase_live():
      return False
    for block in blocks:
      sys.stdout.write(render_markdown(block).rstrip('\n') + '\n')
    if blocks:
      self.rendered = True
    self.pending = remainder
    # show placeholder text while code block is still streaming in
    codePlaceholderText = '… code'
    self._write(f'{DK_GREY}{codePlaceholderText}{COL_END}', codePlaceholderText)
    self.held = True
    return True

  def on_reasoning(self, delta: str):
    # reasoning is only shown while we wait for the answer, so stop once it starts
    if self.raw_only or self.started:
      return
    self._write(f'{DK_GREY}{delta}{COL_END}', delta)

  def on_text(self, delta: str):
    if not self.started:
      # keep any reasoning on screen, separated from the answer that follows it
      self.started = True
      if self.live:
        self._commit_live()
        sys.stdout.write('\n')
    self.pending += delta
    if self.raw_only:
      self._write(delta, delta)
      return
    blocks, remainder = split_markdown_blocks(self.pending)
    if has_open_fence(remainder):
      if blocks or not self.held:
        if not self._hold(blocks, remainder):
          self.raw_only = True
          self._write(delta, delta)
    elif self.held:
      # the code block is complete, so replace the placeholder with the rendered output
      self._render(blocks, remainder)
    else:
      self._write(delta, delta)
      self._render(blocks, remainder)

  def finish(self):
    # render whatever is left once the response is complete
    if self.raw_only:
      sys.stdout.write('\n')
    else:
      if self.pending.strip():
        self._render([self.pending.strip()], '')
      elif self.live:
        # nothing to render, so just keep whatever reasoning is on screen
        self._commit_live()
      elif not self.rendered:
        # nothing was rendered at all so leave stdout alone
        return
      # leave a gap before whatever will be printed next
      sys.stdout.write('\n')
    sys.stdout.flush()


# ---------- Agent loop and context management --------------------------------

USAGE_KEYS = ('prompt', 'completion', 'total', 'cached', 'reasoning', 'requests', 'unreported')

def new_usage() -> dict[str, int]:
  return dict.fromkeys(USAGE_KEYS, 0)

def sum_usage(usages) -> dict[str, int]:
  total = new_usage()
  for u in usages:
    for key in USAGE_KEYS:
      total[key] += u[key]
  return total

class Chat:
  def __init__(self, initial_model: dict):
    self.conversation = []
    self.model = initial_model
    self.done = False
    self._reset_usage()
    self.session = PromptSession(
        ANSI(f"{BR_GREEN}>>> "),
        multiline=False # change to True if we want to allow CR in input
    )

  def _reset_usage(self):
    # token usage per model ref, for the whole session
    self.usage_by_model: dict[str, dict] = {}
    # token usage of the current user turn, which may span several requests
    self.turn_usage = new_usage()
    self.last_turn_usage = None

  def _record_usage(self, usage: dict | None, model_ref: str):
    """Take the turn usage tokens and increment the usage totals per model"""
    for target in (self.usage_by_model.setdefault(model_ref, new_usage()), self.turn_usage):
      target['requests'] += 1
      # usage is None if the provider didn't report it
      if usage is None:
        target['unreported'] += 1
        continue
      for key in ('prompt', 'completion', 'total', 'cached', 'reasoning'):
        target[key] += usage[key]
    if usage is not None:
      self.last_turn_usage = usage

  def _end_turn(self):
    """Show the tokens used by the user turn that has just finished."""
    turn = self.turn_usage
    if sys.stdout.isatty() and turn['requests']:
      session_total = sum_usage(self.usage_by_model.values())['total']
      partial = ' (partial, usage not reported)' if turn['unreported'] else ''
      print(f"{DK_GREY}tokens: input {turn['prompt']:,} · output {turn['completion']:,} · session {session_total:,}{partial}{COL_END}")
    self.turn_usage = new_usage()

  def show_usage(self):
    def requests_total(count: int) -> str:
      return f"{count} {'request' if count == 1 else 'requests'}"

    total = sum_usage(self.usage_by_model.values())
    if not total['requests']:
      print(f'{BR_CYAN}No requests made yet.{COL_END}')
      return
    print(f"{BR_CYAN}Token usage for current session:{COL_END}")
    print(f"{WHITE}  input:       {total['prompt']:>10,}  (cached {total['cached']:,}){COL_END}")
    print(f"{WHITE}  output:      {total['completion']:>10,}  (reasoning {total['reasoning']:,}){COL_END}")
    print(f"{WHITE}  total:       {total['total']:>10,}  ({requests_total(total['requests'])}){COL_END}")

    if self.last_turn_usage:
      u = self.last_turn_usage
      print(f"{BR_CYAN}\nToken usage for last prompt:{COL_END}")
      print(f"{WHITE}  input:       {u['prompt']:>10,}  (cached {u['cached']:,}){COL_END}")
      print(f"{WHITE}  output:      {u['completion']:>10,}  (reasoning {u['reasoning']:,}){COL_END}")
      print(f"{WHITE}  total:       {u['total']:>10,}{COL_END}")

    if len(self.usage_by_model) > 1:
      print(f'{BR_CYAN}\nToken usage by model:{COL_END}')
      for ref, u in self.usage_by_model.items():
        print(f"{YELLOW}{ref}{COL_END}")
        print(f"{WHITE}  input:       {u['prompt']:>10,}{COL_END}")
        print(f"{WHITE}  output:      {u['completion']:>10,}{COL_END}")
        print(f"{WHITE}  total:       {u['total']:>10,}  ({requests_total(u['requests'])}){COL_END}")
    if total['unreported']:
      print(f"{YELLOW}⚠ {requests_total(total['unreported'])} did not report usage – totals are partial.{COL_END}")

  def _system_message(self):
    main_clause = "You are a helpful assistant called Hans. Please answer questions briefly and professionally, without asking follow up questions. Format all responses using markdown. Don't use markdown tables with more than 4 columns."
    stop_clause = f" You must finish each answer with a '{STOP_CHAR}' stop character."
    prompt = main_clause + (stop_clause if self.model['stop_char'] else '')
    if mcp_tools:
      prompt += f" The current working directory is {working_dir}. You will be asked to confirm any tool calls that are outside the working directory."
    return {
      'role': 'system',
      'content': prompt
    }

  def start(self, initial_prompt: str, one_shot: bool):
    self.conversation.append(self._system_message())
    prompt = initial_prompt

    # Long responses from llama will be truncated, so when we detect truncation we do a continuation prompt.
    # System prompt asks for a stop character so we can detect truncation, or for OpenAI etc. we check for it reaching max_tokens.
    # Either way, we limit the number of continuation requests in case the model fails to stop.
    truncated = False
    truncation_count = 0
    TRUNCATION_LIMIT = 5

    # tracks the conversation message index where tool_calls started, so tool calls can be pruned afterwards
    tool_call_start = None

    # limits consecutive turns with tool call errors, so a model can't loop forever
    bad_tool_calls = 0
    TOOL_ERROR_LIMIT = 3

    if len(prompt):
      self.conversation.append({ 'role': 'user', 'content': prompt })
      ask_prompt = False
    else:
      ask_prompt = True

    while not self.done:
      if ask_prompt:
        # get user prompt 
        # patch_stdout lets background threads print without corrupting the prompt
        with patch_stdout(raw=True):
          prompt = self.session.prompt()
        if (prompt[:1] == '/'):
          self._dispatch_command(prompt[1:])
          ask_prompt = True
          continue
          
        bad_tool_calls = 0
        self.turn_usage = new_usage()
        self.conversation.append({ 'role': 'user', 'content': prompt })

      printer = StreamPrinter()
      answer, reasoning, reasoning_key, truncated, tool_calls, usage = prompt_llm(self.model, self.conversation, printer.on_text, printer.on_reasoning)
      printer.finish()
      self._record_usage(usage, self.model['ref'])
      
      if tool_calls:
        if tool_call_start is None:
          tool_call_start = len(self.conversation)
        assistant_message = { 'role': 'assistant', 'content': '', 'tool_calls': tool_calls }
        if reasoning: # add chain-of-thought to assistant message - needed for tool calls next time round
          assistant_message[reasoning_key] = reasoning
        self.conversation.append(assistant_message)
        turn_had_bad_call = False
        for tc in tool_calls:
          fn = tc['function']['name']
          raw_args = tc['function'].get('arguments') or '{}'  # some models send '' for no-arg tools
          try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
              raise ValueError('arguments must be a JSON object')
          except (json.JSONDecodeError, ValueError) as err:
            # model gave invalid tool arguments, so reply with an error result so the model can retry
            turn_had_bad_call = True
            print(f'{RED}Invalid arguments for tool {fn}: {err}{COL_END}')
            hint = ' The arguments appear to have been truncated, use smaller inputs.' if truncated else ''
            content = json.dumps({ 'error': f'Invalid JSON arguments: {err}. Received: {raw_args[:500]}.{hint} '
                                            'Retry the call with valid JSON arguments.' })
          else:
            print(f"{DK_GREY}Calling tool: {fn.replace('__', ' ')} {args}{COL_END}")
            content = json.dumps(run_tool(fn, args))
          self.conversation.append({ 'role': 'tool', 'tool_call_id': tc['id'], 'name': fn, 'content': content })

        bad_tool_calls = bad_tool_calls + 1 if turn_had_bad_call else 0
        if bad_tool_calls >= TOOL_ERROR_LIMIT:
          print(f'{RED}Too many invalid tool calls, giving up.{COL_END}')
          self.conversation = self.conversation[:tool_call_start]
          tool_call_start = None
          bad_tool_calls = 0
          self._end_turn()
          if one_shot:
            exit()
          ask_prompt = True
          continue

        ask_prompt = False
        continue
      
      # if we were making tool_calls, then at this point the tool calling is over and answer should contain the final result 
      if tool_call_start is not None:
        # we can now prune the tool_calls and tool results to save tokens.
        self.conversation = self.conversation[:tool_call_start]
        tool_call_start = None
      
      if answer is None:
        answer = ''

      if not answer.strip():
        # no answer and no tool calls, so there is nothing to add to the conversation
        print(f'No response, try again.\n')
        self._end_turn()
        if one_shot:
          exit()
        if truncation_count > 0:
          # abandon continuation, remove the last 'Please continue' prompt from history
          self.conversation = self.conversation[:-1]
          truncation_count = 0
        ask_prompt = True
        continue

      truncated = truncated and truncation_count < TRUNCATION_LIMIT

      if (one_shot and not truncated):
        self._end_turn()
        exit()
        continue

      assistant_content = answer
      if truncation_count > 0:
        # we've already done a continuation prompt, so strip the last assistant and user prompt from history,
        # and concat the previous partial answer with the current continued answer
        previous = self.conversation[-2]['content']
        self.conversation = self.conversation[:-2]
        assistant_content = previous + answer

      self.conversation.append({ 'role': 'assistant', 'content': assistant_content })

      if truncated:
        print(f'...\n')
        self.conversation.append({ 'role': 'user', 'content': 'Please continue.' })
        truncation_count += 1
        ask_prompt = False
      else:
        truncation_count = 0
        ask_prompt = True

      if len(self.conversation) > AUTO_COMPACT_THRESHOLD:
        # compact conversation to reduce token usage
        self.compact()

      if ask_prompt:
        # the final answer is complete (compaction included), not mid tool loop or continuation
        self._end_turn()

  def clear(self):
    self.conversation = []
    self.conversation.append(self._system_message())
    self._reset_usage()
    print(f'{BR_CYAN}Conversation cleared.{COL_END}')

  def compact(self):
    conv_len = len(self.conversation)
    # the minimum number of messages to keep in conversation after compacting 
    MIN_MESSAGES = 10
    # only compact if conversation is big enough (also allowing for system message and a couple of exchanges)
    if conv_len < MIN_MESSAGES + 5: 
      print(f'{BR_CYAN}Compaction not needed.{COL_END}')
      return
    # the index which we compact to
    compaction_index = conv_len - MIN_MESSAGES
    # keeping initial system prompt, summarise oldest messages
    summary, usage, summary_model_ref = get_summary(self.model, self.conversation[1:compaction_index])
    self._record_usage(usage, summary_model_ref)
    summary_message = { 'role': 'assistant', 'content': summary }
    self.conversation = [self._system_message()] + [summary_message] + self.conversation[compaction_index:]
    print(f'{BR_CYAN}Conversation compacted.{COL_END}')

  def _print_models(self):
    print(f'{BR_CYAN}Current model: {WHITE}{self.model["ref"]}{COL_END}')
    print(f'{BR_CYAN}Available models:{COL_END}')
    for pname, refs in available_models().items():
      model_list = '\n    '.join(ref.split('/', 1)[1] for ref in refs)
      print(f'{BR_YELLOW}  {pname}/\n{WHITE}    {model_list}{COL_END}')

  def set_model(self, cmd_args):
    # reload providers config so any edits or env var changes can take effect
    err = load_providers_config()
    if err:
      print(f'{RED}{err}{COL_END}')
      print(f'{YELLOW}Using previously loaded providers config.{COL_END}')
    if len(cmd_args)==0:
      self._print_models()
      return
    model, err = resolve_model(cmd_args[0])
    if err:
      print(f'{RED}{err}{COL_END}')
      self._print_models()
      return
    self.model = model
    if len(self.conversation) > 0:
      # system message can be model dependent, so update it
      self.conversation[0] = self._system_message()
    print(f'{BR_CYAN}Model changed to: {self.model["ref"]}{COL_END}')

  def change_dir(self, cmd_args):
    global working_dir
    if len(cmd_args) == 0:
      # no args, so just show the current directory
      print(f'{BR_CYAN}Working directory: {working_dir}{COL_END}')
      return
    target = os.path.realpath(os.path.join(working_dir, os.path.expanduser(' '.join(cmd_args))))
    if not os.path.isdir(target):
      print(f'{BR_CYAN}Not a directory: {target}{COL_END}')
      return
    working_dir = target
    os.chdir(working_dir)
    if len(self.conversation) > 0:
      # update the system message so it has the new working directory
      self.conversation[0] = self._system_message()
    print(f'{BR_CYAN}Working directory changed to: {working_dir}{COL_END}')

  def _quit(self):
    self.done = True
    print(f'{BR_CYAN}Bye!{COL_END}')

  def _dispatch_command(self, command: str):
    commands = {
      'cd': self.change_dir,
      'clear': self.clear,
      'compact': self.compact,
      'model': self.set_model,
      'usage': self.show_usage,
      'quit': self._quit,
    }

    cmd_parts = command.split(' ')
    handler = commands.get(cmd_parts[0].lower())
    if handler:
      if len(inspect.signature(handler).parameters) == 0:
        handler()
      else:
        handler(cmd_parts[1:])
    else:
      command_list = '\n/'.join(commands.keys())
      print(f'{BR_CYAN}Available commands: \n{WHITE}/{command_list}{COL_END}')
    print('')
      

def image_to_text(prompt: str, image_filename: str, one_shot: bool):
  """image-to-text is a special case. It always uses a specific Workers AI model via a native endpoint"""
  if len(prompt)==0:
    prompt = f'Please describe the image in the attached file {image_filename}'
  with open(image_filename, "rb") as file:
    blob = file.read()
    payload = {
      "image": list(blob),
      "prompt": prompt,
      "max_tokens": 1024,
    }

  IMAGE_MODEL = '@cf/llava-hf/llava-1.5-7b-hf'
  cloudFlareAccount = os.environ.get('CLOUDFLARE_ACCOUNT')
  if cloudFlareAccount == None:
    print('You need to set CLOUDFLARE_ACCOUNT env var with your account ID.')
    exit(1)
  apiToken = os.environ.get('CLOUDFLARE_API_TOKEN')
  if apiToken == None:
    print('You need to set CLOUDFLARE_API_TOKEN with your CloudFlare Workers AI API token.')
    exit(1)
  creds = { 'account': cloudFlareAccount, 'token': apiToken }

  answer = synchronous_llm_request(creds, IMAGE_MODEL, payload)
  if len(answer):
    print(render_markdown(answer))


try:
  parser = argparse.ArgumentParser(description=f'{BR_GREEN}Hans 🐴 {GREEN}Your command-line AI assistant{COL_END}')
  parser.add_argument('text', type=str, nargs='*', default=[], help='initial question to ask.')
  parser.add_argument('-q', '--quick', action='store_true', help='quick mode. Ask a single question then exit. If not set, defaults to conversation mode.')
  parser.add_argument('-m', '--model', type=str, default=None, metavar='MODEL', help='choose which model to use. Models are defined in providers.json. Model should be specified as <provider>/<model-name> or just <model-name> if unique. Defaults to defaultModel from providers.json, or the first model listed.')
  parser.add_argument('-i', '--image', type=str, default='',  help='Path to an image file, for image-to-text inference (using llava model).')
  args = parser.parse_args()
  # take any command line text
  prompt = ' '.join(args.text)
  if not sys.stdin.isatty():
    # append any piped stdin
    prompt = prompt + ' ' + sys.stdin.read()
  if len(args.image):
    if not os.path.exists(args.image):
      argparse.ArgumentParser().error(f"Image file '{args.image}' not found.")
    image_to_text(prompt, args.image, args.quick)
  else:
    err = load_providers_config()
    if err:
      print(f'{RED}{err}{COL_END}')
      sys.exit(1)
    model, err = resolve_model(args.model or initial_model_ref())
    if err:
      print(f'{RED}{err}{COL_END}')
      sys.exit(1)
    load_mcp_config()
    load_permissions()
    connect_mcp_servers()
    chat = Chat(model)
    chat.start(prompt, args.quick)
except (KeyboardInterrupt, EOFError):
  print(YELLOW + '\nExiting...' + COL_END + '\n')
  sys.exit(0)


