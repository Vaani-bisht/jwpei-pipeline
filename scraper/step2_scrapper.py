import csv
import json
import os
import re
from curl_cffi import requests
from bs4 import BeautifulSoup

def generate_handle(title):
    """Generates a clean URL handle from the product title."""
    if not title:
        return ""
    handle = title.lower()
    handle = handle.replace("'", "").replace("’", "")
    handle = re.sub(r"[^a-z0-9\s-]", "", handle)
    handle = re.sub(r"[\s-]+", "-", handle)
    return handle.strip("-")

def clean_html(raw_html):
    """Removes HTML tags and joins text elements with a comma separator."""
    if not raw_html:
        return ""
    
    soup = BeautifulSoup(raw_html, "html.parser")
    
    # Extract text and use a comma separator for HTML blocks
    text = soup.get_text(separator=", ", strip=True)
    
    # Clean up redundant commas or spaces created by deeply nested tags
    text = re.sub(r'(,\s*)+', ', ', text)
    text = re.sub(r' +', ' ', text)
    
    return text.strip(", ")

def extract_handle_from_url(url):
    """Extracts the product handle from the standard JW PEI product URL."""
    base_path = url.split("?")[0].split("#")[0]
    return base_path.rstrip("/").split("/")[-1]

def scrape_jwpei_api(input_csv_path, output_csv_path):
    api_headers = {
        "Host": "www.jwpei.com",
        "Accept": "application/json", 
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:152.0) Gecko/20100101 Firefox/152.0",
        "Content-Type": "application/json",
        "X-Shopify-Storefront-Access-Token": "983f93e7fd2fc14862242f61a6fcdb0f",
        "Origin": "https://www.jwpei.com",
        "Connection": "keep-alive"
    }

    graphql_query = """
    query productDetails($handle: String!, $variantsCursor: String) @inContext(country: US, language: EN) {
        product(handle: $handle) {
            id
            handle
            title
            vendor
            availableForSale
            onlineStoreUrl
            descriptionHtml
            priceRange {
                minVariantPrice { amount }
            }
            featuredImage { url }
            options { name values }
            images(first: 250) {
                nodes { url }
            }
            variants(first: 250, after: $variantsCursor) {
                nodes {
                    id
                    availableForSale
                    price { amount }
                    sku
                    selectedOptions { name value }
                }
            }
        }
    }
    """

    output_headers = [
        "ProductUrl", "Title", "Handle", "Color", "SKU", "Category", 
        "Vendor", "CompareAtPrice", "Availability", "Price", 
        "Size", "ImageUrl", "ImageLinks", "Description"
    ]

    if not os.path.exists(input_csv_path):
        print(f"[-] Input file '{input_csv_path}' not found.")
        return

    seen_urls = set()
    total_processed = 0

    print(f"[*] Reading URLs from: {input_csv_path}")
    print(f"[*] Writing real-time data to: {output_csv_path}")

    with open(input_csv_path, mode="r", newline="", encoding="utf-8") as infile, \
         open(output_csv_path, mode="w", newline="", encoding="utf-8") as outfile:
        
        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=output_headers)
        writer.writeheader()

        with requests.Session(impersonate="chrome") as session:
            session.headers.update(api_headers)
            
            for row in reader:
                input_url = row.get("ProductUrl", "").strip()
                input_category = row.get("Category", row.get("Collections", "")).strip()
                
                if not input_url or input_url in seen_urls:
                    continue
                
                seen_urls.add(input_url)
                product_handle = extract_handle_from_url(input_url)
                
                if not product_handle:
                    continue
                
                payload = {
                    "query": graphql_query,
                    "variables": {
                        "handle": product_handle,
                        "variantsCursor": None
                    }
                }

                try:
                    response = session.post(
                        "https://www.jwpei.com/api/2025-10/graphql.json", 
                        json=payload, 
                        timeout=30
                    )
                    
                    if response.status_code != 200:
                        print(f"[-] HTTP Error {response.status_code} for {product_handle}")
                        continue
                    
                    json_data = response.json()
                    product_data = json_data.get("data", {}).get("product")
                    
                    if not product_data:
                        print(f"[-] No product data returned for {product_handle}. It may be unavailable.")
                        continue

                    raw_title = product_data.get("title", "")
                    color = ""
                    for opt in product_data.get("options", []):
                        if "color" in opt.get("name", "").lower():
                            color = opt.get("values", [""])[0]
                            break
                    if not color and " - " in raw_title:
                        color = raw_title.split(" - ")[-1].strip().title()

                    clean_title = raw_title.replace(" - ", " ").replace("-", " ")
                    clean_title = re.sub(r' +', ' ', clean_title).strip()
                    title = f"JW PEI {clean_title}".title()
                    handle = generate_handle(title)

                    variants = product_data.get("variants", {}).get("nodes", [])
                    sku = variants[0].get("sku", "") if variants else ""
                    
                    raw_price = product_data.get("priceRange", {}).get("minVariantPrice", {}).get("amount", "0.0")
                    clean_price = raw_price.replace("$", "").replace(",", "").strip()
                    
                    # --- ISOLATED SIZE LOGIC ---
                    size_list = []
                    has_size_option = False
                    is_shoes = "shoes" in input_category.lower()
                    
                    for variant in variants:
                        for option in variant.get("selectedOptions", []):
                            if "size" in option.get("name", "").lower():
                                has_size_option = True
                                raw_size_val = option.get("value", "").strip()
                                
                                # Use Regex to extract only the numeric component (e.g., '6.5' from '6.5 | US')
                                num_match = re.search(r"(\d+(\.\d+)?)", raw_size_val)
                                
                                if num_match:
                                    clean_sz = num_match.group(1)
                                    
                                    if is_shoes:
                                        try:
                                            # Apply UK conversion logic cleanly to the extracted number
                                            us_num = float(clean_sz)
                                            uk_num = us_num - 2
                                            
                                            # Drop the .0 if it's a whole number
                                            size_val = str(int(uk_num)) if uk_num.is_integer() else str(uk_num)
                                        except ValueError:
                                            size_val = clean_sz
                                    else:
                                        size_val = clean_sz
                                else:
                                    # Fallback for alphabetical sizes like "Small" or "OS"
                                    size_val = raw_size_val
                                
                                # Append OutofStock firmly to the end
                                if not variant.get("availableForSale", False):
                                    size_val += "OutofStock"
                                    
                                size_list.append(size_val)
                    
                    final_size = ";".join(size_list) if has_size_option else "OS"
                    
                    main_image = product_data.get("featuredImage", {}).get("url", "")
                    all_image_nodes = product_data.get("images", {}).get("nodes", [])
                    
                    image_links = [img.get("url", "") for img in all_image_nodes if img.get("url", "") and img.get("url", "") != main_image]
                    image_links_string = ";".join(image_links)
                    
                    description = clean_html(product_data.get("descriptionHtml", ""))

                    product_row = {
                        "ProductUrl": input_url,
                        "Title": title,
                        "Handle": handle,
                        "Color": color,
                        "SKU": sku,
                        "Category": input_category,
                        "Vendor": "Jw Pei",
                        "CompareAtPrice": "",
                        "Availability": str(product_data.get("availableForSale", False)),
                        "Price": clean_price,
                        "Size": final_size,
                        "ImageUrl": main_image,
                        "ImageLinks": image_links_string,
                        "Description": description
                    }

                    writer.writerow(product_row)
                    outfile.flush()
                    
                    total_processed += 1
                    print(f"[+] Saved: {title}")

                except json.JSONDecodeError:
                    print(f"[-] Failure decoding JSON from endpoint for handle: {product_handle}")
                except Exception as e:
                    print(f"[-] Processing error on {product_handle}: {e}")

    print(f"\n✅ Extraction Complete! {total_processed} items securely written to {output_csv_path}.")

if __name__ == "__main__":
    INPUT_FILE = "../data/bags_product_urls.csv"
    OUTPUT_FILE = "../data/bags_scraped_data.csv"
    
    scrape_jwpei_api(INPUT_FILE, OUTPUT_FILE)