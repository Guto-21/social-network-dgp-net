# Data Dictionary

This document summarizes the expected data structure for the DGP-Net project. The public repository only provides anonymized synthetic examples. The full dataset is not included.

## Directory layout

```text
data/
├── raw/
│   ├── events.txt
│   └── posts/
│       ├── <event_id>.json
│       └── ...
├── interim/
│   └── llm_emotions.json
└── processed/
    └── graphs.pt
```

## `raw/events.txt`

Each line corresponds to one event-level propagation graph.

```text
eid:<event_id>    label:<0_or_1>    <post_id_1> <post_id_2> ...
```

| Field | Meaning |
|---|---|
| `eid` | Event ID. Each event is treated as one propagation graph. |
| `label` | Event-level label. In the project, labels are mapped to negative / non-negative information classes. |
| post ID list | Post nodes included in the event propagation chain. |

## `raw/posts/*.json`

Each JSON file stores post-level objects. A post object may contain the following fields.

| Field | Meaning | Usage |
|---|---|---|
| `id` | Post ID | Node identifier |
| `mid` | Weibo message ID | Auxiliary identifier |
| `uid` | User ID | User identifier; anonymize before public release |
| `text` | Post text | LLM emotion extraction input |
| `original_text` | Original text | Backup text field |
| `parent` | Parent post ID | Used to construct propagation edge `parent -> current` |
| `reposts_count` | Repost count | Engagement / influence feature |
| `comments_count` | Comment count | Engagement feature |
| `attitudes_count` | Like count | Engagement feature |
| `followers_count` | Follower count | User influence feature |
| `friends_count` | Following / friend count | User profile feature |
| `statuses_count` | Number of historical posts | User activity feature |
| `favourites_count` | Number of favorites | User profile feature |
| `verified` | Whether the account is verified | User credibility / influence feature |
| `verified_type` | Verification type | User profile feature |
| `gender` | User gender field | Optional user feature; anonymize or remove when needed |
| `province`, `city`, `user_location` | Location fields | Sensitive; remove or mask in public samples |
| `user_description` | User profile description | Sensitive; remove or anonymize in public samples |
| `user_avatar`, `picture` | Image URLs | Do not include in public samples |
| `t` | Timestamp | Temporal feature |

## `interim/llm_emotions.json`

The LLM emotion cache maps each post ID to nine emotion scores. In the original runtime output, each value is a serialized JSON string:

```json
{
  "66912": "{\"anxiety\": 0.6, \"depression\": 0.0, \"anger\": 0.0, \"fear\": 1.9, \"sadness\": 1.5, \"disgust\": 0.0, \"shame\": 0.3, \"envy\": 1.0, \"fatigue\": 1.8}"
}
```

The nine emotion dimensions are:

| Dimension | Meaning |
|---|---|
| `anxiety` | 焦虑 |
| `depression` | 抑郁 |
| `anger` | 愤怒 |
| `fear` | 恐惧 |
| `sadness` | 悲伤 |
| `disgust` | 厌恶 |
| `shame` | 羞耻 |
| `envy` | 嫉妒 |
| `fatigue` | 疲惫 |

The model uses these values as part of the node feature vector.

## Model input

The final graph input can be summarized as:

```text
x = [user/profile features + nine-dimensional LLM emotion vector]
edge_index = directed propagation edges built from parent-child repost relations
y = event or node-level negative information label
```

## Public-release rule

Do not upload full raw data or full LLM caches to GitHub. They may contain original text, user IDs, locations, profile descriptions, avatar URLs, and detailed repost chains. Use `sample_data/` for anonymized format examples.
