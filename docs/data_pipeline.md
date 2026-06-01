# Data Pipeline

The original dataset is organized around event-level propagation graphs.

## 1. Raw event index

`data/raw/events.txt` stores event-level propagation chains. Each line follows the format:

```text
eid:<event_id>    label:<0_or_1>    <post_id_1> <post_id_2> ...
```

Each `eid` corresponds to one propagation event, and the following post IDs are the nodes belonging to that event. The label is the event-level negative / non-negative label used in the detection task.

## 2. Raw post files

`data/raw/posts/` contains JSON files with post-level objects. A typical post includes:

```json
{
  "id": "post_id",
  "uid": "user_id",
  "text": "post text",
  "original_text": "original post text",
  "parent": null,
  "reposts_count": 2638,
  "comments_count": 569,
  "attitudes_count": 0,
  "followers_count": 5067816,
  "friends_count": 175,
  "verified": false,
  "gender": "m",
  "t": 1291221273
}
```

These fields are used in three ways:

- `text` / `original_text`: input to the LLM emotion scoring module.
- user and engagement fields: converted into node profile features.
- `parent`: used to build directed propagation edges from parent posts to reposts.

## 3. Interim LLM emotion cache

`data/interim/llm_emotions.json` stores cached LLM outputs. In the original project, the file maps each post ID to a serialized JSON string:

```json
{
  "66912": "{\"anxiety\": 0.6, \"depression\": 0.0, \"anger\": 0.0, \"fear\": 1.9, \"sadness\": 1.5, \"disgust\": 0.0, \"shame\": 0.3, \"envy\": 1.0, \"fatigue\": 1.8}"
}
```

The loader parses this file into a nine-dimensional emotion vector:

```text
anxiety, depression, anger, fear, sadness, disgust, shame, envy, fatigue
```

The public repository provides a simplified anonymized sample under `sample_data/interim/llm_emotions_sample.json`.

## 4. Graph construction

For each event:

1. read the post ID list from `events.txt`;
2. load the corresponding post objects from `posts/`;
3. read cached emotion vectors from `llm_emotions.json`;
4. concatenate user/profile features and nine-dimensional emotion features as node features;
5. use `parent -> child` repost relations as graph edges;
6. build PyTorch Geometric graph objects for training and evaluation.

The final model input can be summarized as:

```text
x = [user/profile features + 9-dimensional emotion vector]
edge_index = repost parent-child propagation edges
y = event or node-level negative-risk label
```

## Public data policy

The full raw data is not included because it contains original social media text, user IDs, profile fields, repost chains, and LLM annotation caches. The repository only includes synthetic samples that preserve the file format.
