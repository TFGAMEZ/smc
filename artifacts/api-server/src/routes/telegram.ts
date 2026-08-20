import { Router, type IRouter, type Request, type Response } from "express";
import { ReplitConnectors } from "@replit/connectors-sdk";

const router: IRouter = Router();

async function telegramRequest(
  method: string,
  body: Record<string, unknown> = {},
): Promise<{ status: number; payload: unknown }> {
  const connectors = new ReplitConnectors();
  const response = await connectors.proxy("telegram", `/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return { status: response.status, payload: await response.json() };
}

async function handle(
  request: Request,
  response: Response,
  method: string,
  body: Record<string, unknown> = {},
) {
  try {
    const result = await telegramRequest(method, body);
    response.status(result.status).json(result.payload);
  } catch (error) {
    request.log.error({ err: error }, "Telegram connector request failed");
    response.status(502).json({ ok: false, description: "Telegram connector request failed" });
  }
}

router.post("/telegram/me", (req, res) => handle(req, res, "getMe"));
router.post("/telegram/chat", (req, res) => handle(req, res, "getChat", req.body ?? {}));
router.post("/telegram/updates", (req, res) => handle(req, res, "getUpdates", req.body ?? {}));
router.post("/telegram/send", (req, res) => handle(req, res, "sendMessage", req.body ?? {}));

export default router;