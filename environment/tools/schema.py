"""Structured action space definitions (12 atomic Blender tools) for VLM RL.

All tools are composable geometric/scene primitives rather than category-hardcoded
modeling templates. Schema follows OpenAI/Qwen function-calling JSON Schema format.
"""

from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_primitive",
            "description": "Create a basic 3D primitive mesh object in the scene.",
            "parameters": {
                "type": "object",
                "properties": {
                    "primitive_type": {
                        "type": "string",
                        "enum": ["cube", "cylinder", "sphere", "cone", "plane", "torus"],
                    },
                    "name": {"type": "string"},
                    "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "rotation": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "scale": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 4},
                },
                "required": ["primitive_type", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_mesh",
            "description": "Create a custom polygon mesh from explicit vertices and face index lists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "vertices": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "maxItems": 256,
                    },
                    "faces": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}, "minItems": 3},
                        "maxItems": 256,
                    },
                    "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 4},
                },
                "required": ["name", "vertices", "faces"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_transform",
            "description": "Update location, rotation (degrees), and/or scale of an existing object.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "rotation": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "scale": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extrude_face",
            "description": "Extrude faces selected by direction ('top','bottom','front','back','left','right') or face index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "selector": {
                        "type": "string",
                        "enum": ["top", "bottom", "front", "back", "left", "right"],
                    },
                    "distance": {"type": "number"},
                    "scale_factor": {"type": "number"},
                },
                "required": ["name", "selector", "distance"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bevel",
            "description": "Apply a bevel operation to edges of a mesh object.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "width": {"type": "number"},
                    "segments": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "required": ["name", "width"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "boolean_difference",
            "description": "Subtract a cutter mesh object from a target mesh object using Boolean Difference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "cutter": {"type": "string"},
                    "delete_cutter": {"type": "boolean"},
                },
                "required": ["target", "cutter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_modifier",
            "description": "Add and optionally apply a Blender modifier (MIRROR, SUBSURF, SOLIDIFY, BEVEL, ARRAY).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "modifier_type": {
                        "type": "string",
                        "enum": ["MIRROR", "SUBSURF", "SOLIDIFY", "BEVEL", "ARRAY"],
                    },
                    "params": {"type": "object"},
                    "apply": {"type": "boolean"},
                },
                "required": ["name", "modifier_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_object",
            "description": "Delete a named object from the scene.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_mesh",
            "description": "Inspect geometry and topology statistics (vertices, faces, bbox, non-manifold edges) of an object.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scene_state",
            "description": "Return a summary of all mesh objects currently in the scene and their bounding boxes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_scene",
            "description": "Render the current 3D scene from one or more viewpoints for visual feedback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "views": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["iso", "front", "side", "top"]},
                    },
                    "resolution": {"type": "integer", "minimum": 128, "maximum": 1024},
                    "samples": {"type": "integer", "minimum": 4, "maximum": 64},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_model",
            "description": "Export all mesh objects in the scene to a GLB file and signal completion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                },
            },
        },
    },
]

VALID_TOOL_NAMES: set[str] = {t["function"]["name"] for t in TOOL_SCHEMAS}


def validate_tool_call(tool_call: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(tool_call, dict):
        return False, "tool_call must be a JSON object"
    name = tool_call.get("name")
    args = tool_call.get("arguments", {})
    if name not in VALID_TOOL_NAMES:
        return False, f"Unknown tool '{name}'. Valid tools: {sorted(VALID_TOOL_NAMES)}"
    if not isinstance(args, dict):
        return False, "'arguments' must be a JSON object"

    schema = next(t["function"]["parameters"] for t in TOOL_SCHEMAS if t["function"]["name"] == name)
    for req in schema.get("required", []):
        if req not in args:
            return False, f"Missing required argument '{req}' for tool '{name}'"
    return True, "ok"
