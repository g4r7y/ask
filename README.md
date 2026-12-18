# Hans

## Overview

**Hans is a lightweight command-line LLM client.**

Named after the seemingly clever horse.
It can be used as a coding assistant or general chatbot.

It supports:
* multiple inference providers (e.g. CloudFlare Workers AI, AWS Bedrock, OpenRouter)
* any model that has an OpenAI-compatible chat completions endpoint
* authentication via API token only (not OAuth)
* rendering of markdown responses, with syntax highlighting
* streaming
* reasoning
* context management, auto-compaction
* token usage reporting
* MCP tool calling
* permissions for tool calls

## Requirements

* Python 3.x
* An account and API key with at least one provider, e.g. CloudFlare with Workers AI API enabled

## Setup

Install required Python libraries, e.g. using venv:

```bash
python3 -m venv ./myenv
source ./myenv/bin/activate
pip install -r requirements.txt
```

Copy `providers.json.example` to `providers.json` and edit it. See [Providers and models](#providers-and-models).

Copy `mcp.json.example` to `mcp.json` and edit it, if you want to use MCP tools. See [MCP servers](#mcp-servers).

Set the environment variable(s) referenced as `${VAR}` in `baseUrl` and `apiKey` for the providers you use. 
For example, for the CloudFlare provider:
* `CLOUDFLARE_ACCOUNT`: Your CloudFlare account ID
* `CLOUDFLARE_API_TOKEN`: Your CloudFlare Workers AI API token

## Usage

```bash
./hans.py --help
```

### Conversation mode

```bash
./hans.py
```

By default, conversation mode is used. In conversation mode, it will continuously prompt the user for input, building up the conversation context.

### Quick mode

```bash
./hans.py -q
```
If -q is given, then quick mode is used, where it prompts the LLM once then exits.

### Prompt text

You can provide your prompt text as a command line argument. For example:

```bash
./hans.py -q Tell me about horses
```

You can also pipe in a prompt from another command. For example:

```bash
echo "What colour is the sky?" | ./hans.py -q
```

And you can combine command line arguments with file redirected to stdin:

```bash
./hans.py Please can you solve this mathematical problem < maths.txt
```

### Image to text mode

Use the -i option for image-to-text inference. In this mode, the CloudFlare Workers AI, llava model is used, so you will need to set the CLOUDFLARE_ACCOUNT and CLOUDFLARE_API_TOKEN environment variables.

```bash
./hans.py -i horse.png 
```

You can provide your own prompt for a more specific description:

```bash
./hans.py -i horses.jpg Please extract the name and number of each horse
```

### Prompt commands

Commands can be entered at the chat prompt using the `/` prefix:

* `/cd <dir>`: Change the working directory. No argument shows the current working directory. See [file access](#file-system-access)
* `/clear`: Clear the conversation history and start a new conversation.
* `/compact`: Compact the conversation history.
* `/model <model>`: Change the current model. No argument shows the current model and the available models.
* `/usage`: Show token usage for the session (totals, and per model if you have switched models). Providers that don't report usage are flagged as partial.
* `/quit` : Exit.

After each response, a grey line shows the tokens used by that turn (including tool-call rounds and compaction) and the session total. It is hidden when output is piped. Set `ASK_DEBUG_USAGE=1` to print the raw usage object received from the provider.
  
## Providers and models

Providers and their models are defined in `providers.json`, in the same directory as the main script. See the [example providers config](./providers.json.example) to get started.

Provider settings:

* `baseUrl`: the provider's API base URL; `/chat/completions` is appended. `${ENV_VAR}` placeholders are replaced from the environment.
* `apiKey`: the API key, sent as a Bearer token. Use a `${ENV_VAR}` placeholder to read it from the environment rather than storing it in the file
* `models`: list of models, each with:
  * `name`: short name used to select the model (must not contain `/`).
  * `id`: the model name expected by the API.
  * `tools` (optional, default `true`): whether the model supports tool calling.
  * `stopChar` (optional, default `false`): for models that tend to truncate long answers without reporting it (e.g. llama).
  * `maxTokens` (optional, default 2048): the `max_tokens` limit per response. Increase for reasoning models that use many tokens thinking.
  * `extraParams` (optional): an object of model-specific parameters to be merged into the request body, e.g. `{"reasoning_effort": "high"}`.
  * `streamUsage` (optional, default `true`): send `stream_options.include_usage` so the provider reports token usage. Set to `false` for models that reject it.

Top-level settings (both optional):
* `defaultModel`: model to use on startup. Defaults to the first model.
* `compactionModel`: model to use for compacting the conversation history. Defaults to the current model.

You can specify which model to use on startup, rather than using the default model:
```bash
./hans.py --model=cloudflare/gpt-oss-120b
```

You can change model during use with the `/model` command.

Specify a model using `<provider>/<name>`, or just `<name>` if no other provider has a model with that name.

## MCP servers

You can configure MCP servers to allow the model to use custom tools, such as file system access, web fetch and code editing. Tool usage is supported by most modern LLMs.

To configure your choice of MCP servers and tools, create a `mcp.json` file in the same directory as the main script and add your MCP configuration. The JSON format closely matches Claude Desktop's MCP Server config. See the [example MCP config](./mcp.json.example) to get started.

You will be asked for permission when a tool call is made. You can choose to allow or deny all subsequent calls to the same tool. These choices are saved under the `permissions` key in `settings.json`, and apply to future sessions.

```json
{
  "permissions": {
    "allow": ["filesystem__read_file"],
    "deny": ["filesystem__delete_file"]
  }
}
```

## File system access

The working directory is used to restrict MCP tool access to your file system. It is initially the directory you launched from, and can be changed with the `/cd` command. 

If a tool call has a path argument outside the working directory, you will always be prompted, regardless of whether the tool call is set to 'allow' in your permissions settings. 

In your MCP config, use the `${cwd}` placeholder in a MCP server's `args`, `cwd`, `env` or `url` parameters - it will be replaced with the working directory whenever a tool is called.
