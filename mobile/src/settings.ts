import * as SecureStore from "expo-secure-store";
import { restoreSettings } from "./runtime";
import type { RuntimeSettings } from "./types";

const KEY = "pitchcheck-mobile-settings";

export async function loadSettings(): Promise<RuntimeSettings> {
  return restoreSettings(await SecureStore.getItemAsync(KEY));
}

export async function saveSettings(settings: RuntimeSettings): Promise<void> {
  await SecureStore.setItemAsync(KEY, JSON.stringify(settings));
}
