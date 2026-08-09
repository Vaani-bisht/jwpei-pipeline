import csv
import time
import os
import random
from playwright.sync_api import sync_playwright

def append_to_csv(filename, url, collection_name):
    """
    Helper function to instantly append a single row to the CSV.
    Creates the header automatically if the file is new or empty.
    """
    file_exists = os.path.isfile(filename)
    write_header = not file_exists or os.path.getsize(filename) == 0

    with open(filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            # Updated header from 'Category' to 'Collections'
            writer.writerow(['ProductUrl', 'Collections'])
        writer.writerow([url, collection_name])

def scrape_jwpei_catalog():
    # Dictionary mapping the collection labels to their base URLs
    collections_to_scrape = {
        "Women , Bags": "https://www.jwpei.com/collections/bags"
    }
    
    output_file = '../data/bags_product_urls.csv'
    seen_urls = set()
    total_products = 0

    print("Configuring Playwright browser for speed...")
    
    with sync_playwright() as p:
        # Launch Chromium in headless mode
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        
        # ⚡ OPTIMIZATION 1: Intercept and block images, fonts, and CSS to drastically speed up page loads
        def block_aggressively(route):
            if route.request.resource_type in ["image", "media", "font", "stylesheet"]:
                route.abort()
            else:
                route.continue_()
                
        page = context.new_page()
        page.route("**/*", block_aggressively)
        
        # Loop through each collection in our dictionary
        for collection_name, base_url in collections_to_scrape.items():
            print(f"\n=== GATHERING PRODUCT URLS: {collection_name.upper()} ===")
            current_page = 1
            
            while True:
                # Construct the paginated URL
                target_url = f"{base_url}?page={current_page}"
                print(f"Reading Grid Page {current_page} for '{collection_name}'...")
                
                try:
                    # wait_until="domcontentloaded" ensures we don't wait for unnecessary tracking scripts
                    page.goto(target_url, wait_until="domcontentloaded")
                except Exception as e:
                    print(f" 🚨 Error loading page {current_page}: {e}")
                    break
                
                # 🛡️ OPTIMIZATION 2: Randomized sleep to evade basic rate limits
                time.sleep(random.uniform(0.8, 1.5))
                
                # Target the product grid items based on the provided HTML structure
                links = page.locator('.grid__item a').all()
                new_links_on_page = 0
                
                for link in links:
                    href = link.get_attribute('href')
                    if not href:
                        continue
                    
                    # Clean URL and ensure it's a product link
                    clean_url = href.split('?')[0].split('#')[0]
                    
                    if '/products/' in clean_url:
                        # Prepend domain if it's a relative path
                        if clean_url.startswith('/'):
                            clean_url = f"https://www.jwpei.com{clean_url}"
                        
                        # Deduplicate globally across all collections
                        if clean_url not in seen_urls:
                            seen_urls.add(clean_url)
                            append_to_csv(output_file, clean_url, collection_name)
                            new_links_on_page += 1
                            total_products += 1
                
                # Stop condition: If we scraped a page but found 0 new unique URLs, we've hit the end
                if new_links_on_page == 0:
                    print(f"\nNo new links found on Page {current_page}. Reached the end of the '{collection_name}' collection.")
                    break
                    
                print(f"  > Appended {new_links_on_page} new products to CSV.")
                current_page += 1

        print("\nClosing automated browser window...")
        browser.close()
        print(f"✅ Extraction Complete! {total_products} total unique items securely appended to {output_file}.")

if __name__ == "__main__":
    scrape_jwpei_catalog()