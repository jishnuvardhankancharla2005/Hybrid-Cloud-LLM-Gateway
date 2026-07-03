import express from "express";
import path from "path";
import dotenv from "dotenv";
import { createServer as createViteServer } from "vite";
import { MongoClient } from "mongodb";
import { Ollama } from "ollama";

dotenv.config();

const app = express();
app.use(express.json());

const PORT = 3000;

// Initialize Ollama Client
const ollama = new Ollama();

// Initialize MongoDB Client
const mongoUri = process.env.MONGODB_URI || "mongodb://127.0.0.1:27017";
const mongoClient = new MongoClient(mongoUri);

let db: any;
async function connectMongo() {
  try {
    await mongoClient.connect();
    db = mongoClient.db("llmgateway");
    console.log("Connected to MongoDB successfully");
  } catch (err) {
    console.error("MongoDB connection error:", err);
  }
}
connectMongo();

// Chatbot system instruction
const CHATBOT_SYSTEM_INSTRUCTION = `You are "KubeLLM", an interactive senior AI LLMOps Architect and automation orchestrator for this Hybrid-Cloud LLM Gateway simulation lab.
Your goal is to help users learn LLMOps, clarify their doubts, and run automation tasks on this gateway dashboard.

Explain key concepts clearly and concisely with markdown:
- Semantic Caching: how matching query structures using cosine distance can avoid expensive GPU inference.
- Routing policies: "cache-first", "active-active" (load balancing secondary nodes), and "failover" (fallback node on outage).
- Kubernetes Host OS Bridging and Topology maps.

Automation & Actions:
You can perform actions on the gateway by returning the correct action type in the JSON array.
ONLY return an action if the user EXPLICITLY asks for it.
Available actions are:
1. SET_ROUTING_POLICY: { value: "cache-first" | "active-active" | "failover" }
2. SET_SIMILARITY_THRESHOLD: { value: "<float>" } (use only if asked to optimize threshold)
3. TRIGGER_SIMULATOR_PROMPT: { value: "<prompt>" }
4. TOGGLE_OLLAMA: { value: "true" | "false" }
5. TOGGLE_MONGODB: { value: "true" | "false" }
6. CLEAR_LOGS: {}
7. ADD_CACHE_ENTRY: { prompt: "<string>", response: "<string>" }
8. SET_OLLAMA_TIMEOUT: { value: "<float>" }

CRITICAL RULE: Do NOT default to SET_SIMILARITY_THRESHOLD unless explicitly requested! Use the exact action requested by the user.

CRITICAL INSTRUCTION FOR OUTPUT FORMAT:
You MUST return your entire response as a single, valid JSON object matching this schema exactly:
{
  "message": "Your text response, markdown explanations, or confirmation of action.",
  "actions": [
    {
      "type": "Action type. MUST BE EXACTLY ONE OF: SET_ROUTING_POLICY, SET_SIMILARITY_THRESHOLD, TRIGGER_SIMULATOR_PROMPT, TOGGLE_OLLAMA, TOGGLE_MONGODB, CLEAR_LOGS, ADD_CACHE_ENTRY, SET_OLLAMA_TIMEOUT.",
      "payload": {
        "value": "Parameter value for the action (e.g., 'true', 'false', 'cache-first', or a threshold float like '0.85')",
        "prompt": "Used only for ADD_CACHE_ENTRY.",
        "response": "Used only for ADD_CACHE_ENTRY."
      }
    }
  ]
}
If the user's prompt is a normal question and does NOT require an action, leave the "actions" array empty []. Do NOT give dummy actions. ONLY emit actions if the user's prompt specifically requests it!`;

// Endpoint to handle chatbot conversation and automation
app.post("/api/chat", async (req, res) => {
  try {
    const { message, history, metrics } = req.body;
    if (!message) {
      return res.status(400).json({ error: "Message is required" });
    }

    const messages = [];
    
    // Build custom dynamic system instruction containing current system state/metrics
    let systemInstruction = CHATBOT_SYSTEM_INSTRUCTION;
    if (metrics) {
      systemInstruction += `\n\n[CRITICAL LIVE SYSTEM METRICS]:
- Cache Hits: ${metrics.cacheHits}
- Cache Misses: ${metrics.cacheMisses}
- Cache Hit Rate: ${metrics.hitRate}%
- Avg Request Latency: ${metrics.avgRequestLatency?.toFixed(3)}s
- SLA Latency Limit: ${metrics.latencyWarningThreshold}s
- Current Semantic Similarity Threshold: ${metrics.currentThreshold}
- Total Cache Database Size: ${metrics.cacheCount} entries

Evaluate these real-time metrics when responding or executing dynamic similarity optimization.`;
    }
    
    messages.push({ role: "system", content: systemInstruction });

    // Format chat history for Ollama
    if (history && Array.isArray(history)) {
      for (const msg of history) {
        messages.push({
          role: msg.role === "user" ? "user" : "assistant",
          content: msg.parts[0]?.text || ""
        });
      }
    }

    // Append current user message
    messages.push({
      role: "user",
      content: message
    });

    const response = await ollama.chat({
      model: "mistral",
      messages: messages,
      format: "json",
      options: {
        temperature: 0.2,
      }
    });

    let result: any = {};
    try {
      const rawContent = response.message.content || "{}";
      const cleaned = rawContent.replace(/```json/gi, "").replace(/```/g, "").trim();
      result = JSON.parse(cleaned);
      if (!result.message) {
        result.message = rawContent;
      }
      if (!Array.isArray(result.actions)) {
        result.actions = [];
      }
    } catch (parseError) {
      console.warn("Failed to parse Ollama JSON:", response.message.content);
      
      // Fallback manual parsing if Mistral generated an array of tool_calls instead of our schema
      let fallbackActions = [];
      if (response.message.content.includes("execute_action")) {
        try {
          const match = response.message.content.match(/\[.*?\]/s);
          if (match) {
             const parsedArr = JSON.parse(match[0]);
             fallbackActions = parsedArr.map((tc: any) => tc.arguments || tc.function?.arguments);
          }
        } catch(e) {}
      }

      result = {
        message: "I have processed your request.",
        actions: fallbackActions
      };
    }
    
    // Save to MongoDB
    if (db) {
      await db.collection("chat_logs").insertOne({
        request: message,
        response: result,
        metrics: metrics,
        timestamp: new Date()
      });
    }

    res.json(result);
  } catch (err: any) {
    console.error("Ollama Chat Error:", err);
    res.status(500).json({ error: err.message || "Failed to process chat response" });
  }
});

// Endpoint to generate response using Ollama
app.post("/api/generate", async (req, res) => {
  try {
    const { prompt, systemInstruction } = req.body;
    if (!prompt) {
      return res.status(400).json({ error: "Prompt is required" });
    }
    
    const response = await ollama.generate({
      model: "mistral",
      prompt: prompt,
      system: systemInstruction || "You are a helpful and technical LLMOps assistant. Provide a concise, highly accurate, professional explanation. Limit the answer to 2 or 3 sentences maximum.",
      options: {
        temperature: 0.7,
      },
    });
    
    // Save to MongoDB
    if (db) {
      await db.collection("generate_logs").insertOne({
        prompt: prompt,
        response: response.response,
        timestamp: new Date()
      });
    }

    res.json({
      text: response.response,
    });
  } catch (err: any) {
    console.error("Ollama Generation Error:", err);
    res.status(500).json({ error: err.message || "Failed to generate response" });
  }
});

// In-memory states for simulated cluster services
let serverOllamaOnline = true;
let serverMongodbOnline = true;

app.post("/api/service-status", (req, res) => {
  const { ollama, mongodb } = req.body;
  if (typeof ollama === "boolean") serverOllamaOnline = ollama;
  if (typeof mongodb === "boolean") serverMongodbOnline = mongodb;
  res.json({ success: true, ollama: serverOllamaOnline, mongodb: serverMongodbOnline });
});

app.get("/api/service-status", (req, res) => {
  res.json({ ollama: serverOllamaOnline, mongodb: serverMongodbOnline });
});

// Health Probe Endpoint
app.get("/health", (req, res) => {
  res.json({
    status: serverOllamaOnline && serverMongodbOnline ? "healthy" : "degraded",
    services: {
      ollama: serverOllamaOnline ? "online" : "offline",
      mongodb: serverMongodbOnline ? "online" : "offline"
    },
    timestamp: new Date().toISOString()
  });
});

app.get("/api/health", (req, res) => {
  res.json({
    status: serverOllamaOnline && serverMongodbOnline ? "healthy" : "degraded",
    services: {
      ollama: serverOllamaOnline ? "online" : "offline",
      mongodb: serverMongodbOnline ? "online" : "offline"
    },
    timestamp: new Date().toISOString()
  });
});

// Readiness Probe Endpoint
app.get("/ready", (req, res) => {
  const isReady = serverOllamaOnline && serverMongodbOnline;
  if (isReady) {
    res.status(200).json({
      status: "ready",
      services: {
        ollama: "healthy",
        mongodb: "healthy"
      },
      timestamp: new Date().toISOString()
    });
  } else {
    res.status(503).json({
      status: "not_ready",
      services: {
        ollama: serverOllamaOnline ? "healthy" : "offline/degraded",
        mongodb: serverMongodbOnline ? "healthy" : "offline/degraded"
      },
      timestamp: new Date().toISOString()
    });
  }
});

app.get("/api/ready", (req, res) => {
  const isReady = serverOllamaOnline && serverMongodbOnline;
  if (isReady) {
    res.status(200).json({
      status: "ready",
      services: {
        ollama: "healthy",
        mongodb: "healthy"
      },
      timestamp: new Date().toISOString()
    });
  } else {
    res.status(503).json({
      status: "not_ready",
      services: {
        ollama: serverOllamaOnline ? "healthy" : "offline/degraded",
        mongodb: serverMongodbOnline ? "healthy" : "offline/degraded"
      },
      timestamp: new Date().toISOString()
    });
  }
});

// Vite middleware for development and production build serving
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
