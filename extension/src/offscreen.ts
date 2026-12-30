import { getRuntimeStatus, scoreJobInOffscreen } from './inference';
import type { ExtensionMessage, ExtensionResponse, RuntimeStatus, ScoreResult } from './types';

chrome.runtime.onMessage.addListener(
  (
    message: ExtensionMessage,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response: ExtensionResponse<ScoreResult | RuntimeStatus>) => void,
  ): boolean => {
    if (!message?.type) return false;

    if (message.type === 'OFFSCREEN_SCORE_REQUEST') {
      scoreJobInOffscreen(message.job, message.contentHash, message.atsVerification)
        .then((result) => sendResponse({ ok: true, data: result }))
        .catch((err) =>
          sendResponse({
            ok: false,
            error: err instanceof Error ? err.message : 'Offscreen scoring error',
          }),
        );
      return true;
    }

    if (message.type === 'OFFSCREEN_STATUS_REQUEST') {
      getRuntimeStatus()
        .then((status) => sendResponse({ ok: true, data: status }))
        .catch((err) =>
          sendResponse({
            ok: false,
            error: err instanceof Error ? err.message : 'Offscreen status error',
          }),
        );
      return true;
    }

    return false;
  },
);
